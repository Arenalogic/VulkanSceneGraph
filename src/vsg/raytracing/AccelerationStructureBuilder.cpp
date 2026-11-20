/* <editor-fold desc="MIT License">

Copyright(c) 2026 Arenalogic

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</editor-fold> */

#include <vsg/core/Exception.h>
#include <vsg/raytracing/AccelerationStructureBuilder.h>
#include <vsg/vk/CommandBuffer.h>

using namespace vsg;

static VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment)
{
    return ((value + alignment - 1) / alignment) * alignment;
}

static bool refits(const AccelerationStructure& structure, VkBuildAccelerationStructureModeKHR mode)
{
    return mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR && structure.updatable();
}

AccelerationStructureBuilder::AccelerationStructureBuilder(Device* in_device, ref_ptr<MemoryBufferPools> in_memoryPools) :
    device(in_device),
    memoryPools(in_memoryPools)
{
    auto properties = device->getPhysicalDevice()->getProperties<VkPhysicalDeviceAccelerationStructurePropertiesKHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR>();
    if (properties.minAccelerationStructureScratchOffsetAlignment > 0) _scratchAlignment = properties.minAccelerationStructureScratchOffsetAlignment;
}

void AccelerationStructureBuilder::reserveScratch(VkDeviceSize size)
{
    if (_scratch && _scratch->range >= size) return;

    _scratch = {};

    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (memoryPools)
    {
        _scratch = memoryPools->reserveBuffer(size, _scratchAlignment, usage, VK_SHARING_MODE_EXCLUSIVE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!_scratch) throw Exception{"Error: vsg::AccelerationStructureBuilder failed to reserve scratch memory.", VK_ERROR_OUT_OF_DEVICE_MEMORY};
    }
    else
    {
        VkMemoryAllocateFlagsInfo memFlags = {};
        memFlags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        memFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        // room for the start of the buffer to be moved up to the scratch alignment
        auto buffer = vsg::createBufferAndMemory(device, size + _scratchAlignment, usage, VK_SHARING_MODE_EXCLUSIVE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &memFlags);
        VkDeviceAddress address = buffer->deviceAddress(device->deviceID);
        _scratch = BufferInfo::create(buffer, alignUp(address, _scratchAlignment) - address, size);
    }
}

// a structure the builder records: refitted, or built into storage that holds the build
static bool recordable(const AccelerationStructure& structure, VkBuildAccelerationStructureModeKHR mode)
{
    return refits(structure, mode) || structure.buildFits();
}

VkDeviceSize AccelerationStructureBuilder::scratchSizeFor(const AccelerationStructures& structures, VkBuildAccelerationStructureModeKHR mode) const
{
    VkDeviceSize totalScratch = 0;
    for (auto& structure : structures)
    {
        if (!recordable(*structure, mode)) continue;
        totalScratch += alignUp(refits(*structure, mode) ? structure->requiredUpdateScratchSize() : structure->requiredScratchSize(), _scratchAlignment);
    }
    return totalScratch;
}

size_t AccelerationStructureBuilder::record(VkCommandBuffer commandBuffer, const AccelerationStructures& structures, VkBuildAccelerationStructureModeKHR mode)
{
    _refused.clear();
    if (structures.empty()) return 0;

    // one range of the scratch buffer per structure recorded
    const VkDeviceSize scratchNeeded = scratchSizeFor(structures, mode);
    if (scratchNeeded > 0) reserveScratch(scratchNeeded);

    VkDeviceAddress scratchAddress = scratchNeeded > 0 ? _scratch->deviceAddress(device->deviceID) : 0;

    _buildInfos.clear();
    _rangeInfos.clear();
    for (auto& structure : structures)
    {
        bool update = refits(*structure, mode);
        if (!update && !structure->buildFits())
        {
            // Vulkan builds only into a destination of the build's size or more (vkCmdBuildAccelerationStructuresKHR):
            // a grown geometry or a compacted structure needs new storage, which is the caller's to place.
            _refused.push_back(structure);
            ++structureBuildRefusedCount;
            continue;
        }
        if (mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR && !update && structure->built &&
            (structure->buildFlags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0)
        {
            ++structureUpdateRefusedCount;
        }
        auto info = structure->buildGeometryInfo(update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR);
        info.scratchData.deviceAddress = scratchAddress;
        scratchAddress += alignUp(update ? structure->requiredUpdateScratchSize() : structure->requiredScratchSize(), _scratchAlignment);

        _buildInfos.push_back(info);
        _rangeInfos.push_back(structure->buildRangeInfos().data());
        structure->markBuilt(update);
        if (update) ++structureUpdateCount;
    }

    if (_buildInfos.empty()) return _refused.size();

    auto extensions = device->getExtensions();
    extensions->vkCmdBuildAccelerationStructuresKHR(commandBuffer, static_cast<uint32_t>(_buildInfos.size()), _buildInfos.data(), _rangeInfos.data());
    ++buildCommandCount;
    structureBuildCount += _buildInfos.size();

    // the structures are read by later builds (a top level structure over these), by queries and copies, and by shaders
    VkMemoryBarrier memoryBarrier{};
    memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memoryBarrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    memoryBarrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
    return _refused.size();
}

size_t AccelerationStructureBuilder::record(CommandBuffer& commandBuffer, const AccelerationStructures& structures, VkBuildAccelerationStructureModeKHR mode)
{
    return record(commandBuffer.vk(), structures, mode);
}

void AccelerationStructureBuilder::recordCompactedSizeQuery(VkCommandBuffer commandBuffer, const AccelerationStructures& structures)
{
    _queryCount = static_cast<uint32_t>(structures.size());
    if (_queryCount == 0) return;

    if (!_queryPool || _queryPool->queryCount < _queryCount)
    {
        _queryPool = QueryPool::create(device, 0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, _queryCount, 0);
    }

    _handles.clear();
    for (auto& structure : structures) _handles.push_back(structure->vk());

    vkCmdResetQueryPool(commandBuffer, *_queryPool, 0, _queryCount);
    device->getExtensions()->vkCmdWriteAccelerationStructuresPropertiesKHR(commandBuffer, _queryCount, _handles.data(), VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, *_queryPool, 0);
}

void AccelerationStructureBuilder::recordCompactedSizeQuery(CommandBuffer& commandBuffer, const AccelerationStructures& structures)
{
    recordCompactedSizeQuery(commandBuffer.vk(), structures);
}

std::vector<VkDeviceSize> AccelerationStructureBuilder::compactedSizes() const
{
    std::vector<VkDeviceSize> sizes;
    if (!_queryPool || _queryCount == 0) return sizes;

    std::vector<uint64_t> results(_queryCount);
    if (_queryPool->getResults(results, 0, VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return sizes;

    sizes.assign(results.begin(), results.end());
    return sizes;
}

void AccelerationStructureBuilder::recordCompaction(VkCommandBuffer commandBuffer, const AccelerationStructures& structures, const std::vector<VkDeviceSize>& sizes, const BufferInfoList& storages)
{
    for (size_t i = 0; i < structures.size() && i < sizes.size(); ++i)
    {
        structures[i]->recordCompaction(commandBuffer, sizes[i], i < storages.size() ? storages[i] : ref_ptr<BufferInfo>{});
    }

    VkMemoryBarrier memoryBarrier{};
    memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memoryBarrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    memoryBarrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
}

void AccelerationStructureBuilder::recordCompaction(CommandBuffer& commandBuffer, const AccelerationStructures& structures, const std::vector<VkDeviceSize>& sizes)
{
    recordCompaction(commandBuffer.vk(), structures, sizes);
}
