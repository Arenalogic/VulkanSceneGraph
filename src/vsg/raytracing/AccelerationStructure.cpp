/* <editor-fold desc="MIT License">

Copyright(c) 2019 Thomas Hogarth

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</editor-fold> */

#include <algorithm>

#include <vsg/core/Exception.h>
#include <vsg/raytracing/AccelerationStructure.h>
#include <vsg/vk/CommandBuffer.h>
#include <vsg/vk/Context.h>

using namespace vsg;

AccelerationStructure::AccelerationStructure(VkAccelerationStructureTypeKHR type, Device* device) :
    _accelerationStructure{},
    _accelerationStructureInfo{},
    _accelerationStructureBuildGeometryInfo{},
    _requiredBuildScratchSize(0),
    _device(device)
{
    _accelerationStructureInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    _accelerationStructureInfo.type = type;
    _accelerationStructureInfo.createFlags = 0; // probably be useful to set this somehow
    _accelerationStructureInfo.buffer = 0;
    _accelerationStructureInfo.deviceAddress = 0;
    _accelerationStructureInfo.offset = 0;
    _accelerationStructureInfo.size = 0;
    _accelerationStructureInfo.pNext = nullptr;

    _accelerationStructureBuildGeometryInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    _accelerationStructureBuildGeometryInfo.type = type;
    _accelerationStructureBuildGeometryInfo.flags = buildFlags;
}

AccelerationStructure::~AccelerationStructure()
{
    releaseRetired();

    if (_accelerationStructure)
    {
        auto extensions = _device->getExtensions();
        extensions->vkDestroyAccelerationStructureKHR(*_device, _accelerationStructure, nullptr);
    }
}

void AccelerationStructure::createStructure(Device* device, VkDeviceSize size, VkAccelerationStructureKHR& structure, ref_ptr<BufferInfo>& storage, uint64_t& handle)
{
    auto extensions = device->getExtensions();
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    if (storage)
    {
        // a range the caller placed: of the structure's size or more, at an offset the structure may start at
        if (!storage->buffer || storage->range < size || (storage->offset % storageAlignment) != 0)
        {
            throw Exception{"Error: vsg::AccelerationStructure storage must be a buffer range of the structure's size or more at a multiple of 256 bytes.", VK_ERROR_INITIALIZATION_FAILED};
        }
    }
    else if (memoryPools)
    {
        storage = memoryPools->reserveBuffer(size, storageAlignment, usage, VK_SHARING_MODE_EXCLUSIVE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!storage)
        {
            throw Exception{"Error: vsg::AccelerationStructure failed to reserve storage from memoryPools.", VK_ERROR_OUT_OF_DEVICE_MEMORY};
        }
    }
    else
    {
        VkMemoryAllocateFlagsInfo memFlags = {};
        memFlags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        memFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        auto buffer = vsg::createBufferAndMemory(device, size, usage, VK_SHARING_MODE_EXCLUSIVE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &memFlags);
        storage = BufferInfo::create(buffer, 0, size);
    }

    VkAccelerationStructureCreateInfoKHR createInfo = _accelerationStructureInfo;
    createInfo.buffer = storage->buffer->vk(device->deviceID);
    createInfo.offset = storage->offset;
    createInfo.size = size;
    VkResult result = extensions->vkCreateAccelerationStructureKHR(*device, &createInfo, nullptr, &structure);
    if (result != VK_SUCCESS)
    {
        throw Exception{"Error: vsg::AccelerationStructure failed to create AccelerationStructure.", result};
    }

    VkAccelerationStructureDeviceAddressInfoKHR deviceAddressInfo{};
    deviceAddressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    deviceAddressInfo.accelerationStructure = structure;
    handle = extensions->vkGetAccelerationStructureDeviceAddressKHR(*device, &deviceAddressInfo);
}

void AccelerationStructure::computeBuildSizes(Device* device)
{
    auto extensions = device->getExtensions();

    _accelerationStructureBuildGeometryInfo.flags = buildFlags;
    _accelerationStructureBuildGeometryInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;

    VkAccelerationStructureBuildSizesInfoKHR accelerationStructureBuildSizesInfo{};
    accelerationStructureBuildSizesInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    extensions->vkGetAccelerationStructureBuildSizesKHR(
        *device,
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &_accelerationStructureBuildGeometryInfo,
        _geometryPrimitiveCounts.data(),
        &accelerationStructureBuildSizesInfo);

    _requiredStorageSize = accelerationStructureBuildSizesInfo.accelerationStructureSize;
    _requiredBuildScratchSize = accelerationStructureBuildSizesInfo.buildScratchSize;
    _requiredUpdateScratchSize = (buildFlags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) ? accelerationStructureBuildSizesInfo.updateScratchSize : 0;

    _buildRangeInfos.clear();
    for (const auto count : _geometryPrimitiveCounts)
    {
        VkAccelerationStructureBuildRangeInfoKHR rangeInfo{};
        rangeInfo.primitiveCount = count;
        _buildRangeInfos.push_back(rangeInfo);
    }
}

void AccelerationStructure::allocate(Device* device, ref_ptr<BufferInfo> storage)
{
    if (_accelerationStructure)
    {
        device->getExtensions()->vkDestroyAccelerationStructureKHR(*device, _accelerationStructure, nullptr);
        _accelerationStructure = VK_NULL_HANDLE;
        _storage = {};
        _handle = 0;
        built = false;
        _builtDescription.clear();
    }

    createStructure(device, _requiredStorageSize, _accelerationStructure, storage, _handle);
    _storage = storage;
    _accelerationStructureInfo.buffer = _storage->buffer->vk(device->deviceID);
    _accelerationStructureInfo.offset = _storage->offset;
    _accelerationStructureInfo.size = _requiredStorageSize;
}

void AccelerationStructure::compile(Context& context)
{
    computeBuildSizes(context.device);
    allocate(context.device);
    context.scratchBufferSize = std::max(_requiredBuildScratchSize, context.scratchBufferSize);
}

VkAccelerationStructureBuildGeometryInfoKHR AccelerationStructure::buildGeometryInfo(VkBuildAccelerationStructureModeKHR mode) const
{
    VkAccelerationStructureBuildGeometryInfoKHR info = _accelerationStructureBuildGeometryInfo;
    info.flags = buildFlags;
    info.mode = mode;
    info.dstAccelerationStructure = _accelerationStructure;
    info.srcAccelerationStructure = (mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) ? _accelerationStructure : VK_NULL_HANDLE;
    info.scratchData.deviceAddress = 0;
    return info;
}

void AccelerationStructure::markBuilt(bool update)
{
    built = true;
    if (update) return;
    _builtDescription.clear();
    describeBuild(_builtDescription);
}

void AccelerationStructure::describeBuild(std::vector<uint64_t>& description) const
{
    description.push_back(static_cast<uint64_t>(_accelerationStructureInfo.type));
    description.push_back(static_cast<uint64_t>(buildFlags));
    description.push_back(_buildRangeInfos.size());
    for (const auto& range : _buildRangeInfos)
    {
        description.push_back(range.primitiveCount);
        description.push_back(range.primitiveOffset);
        description.push_back(range.firstVertex);
        description.push_back(range.transformOffset);
    }
}

bool AccelerationStructure::updatable() const
{
    if (!built || !_accelerationStructure || (buildFlags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) == 0) return false;
    if (_builtDescription.empty()) return false;
    std::vector<uint64_t> now;
    now.reserve(_builtDescription.size());
    describeBuild(now);
    return now == _builtDescription;
}

void AccelerationStructure::recordCompaction(VkCommandBuffer commandBuffer, VkDeviceSize compactedSize, ref_ptr<BufferInfo> storage)
{
    if (!_accelerationStructure || compactedSize == 0) return;

    VkAccelerationStructureKHR compacted{};
    uint64_t compactedHandle = 0;
    createStructure(_device, compactedSize, compacted, storage, compactedHandle);

    VkCopyAccelerationStructureInfoKHR copyInfo{};
    copyInfo.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
    copyInfo.src = _accelerationStructure;
    copyInfo.dst = compacted;
    copyInfo.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
    _device->getExtensions()->vkCmdCopyAccelerationStructureKHR(commandBuffer, &copyInfo);

    _retired.push_back(Retired{_accelerationStructure, _storage});

    _accelerationStructure = compacted;
    _storage = storage;
    _handle = compactedHandle;
    _accelerationStructureInfo.buffer = _storage->buffer->vk(_device->deviceID);
    _accelerationStructureInfo.offset = _storage->offset;
    _accelerationStructureInfo.size = compactedSize;
}

void AccelerationStructure::recordCompaction(CommandBuffer& commandBuffer, VkDeviceSize compactedSize)
{
    recordCompaction(commandBuffer.vk(), compactedSize);
}

void AccelerationStructure::releaseRetired()
{
    if (_retired.empty()) return;

    auto extensions = _device->getExtensions();
    for (auto& retired : _retired)
    {
        extensions->vkDestroyAccelerationStructureKHR(*_device, retired.structure, nullptr);
    }
    _retired.clear();
}
