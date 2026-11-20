/* <editor-fold desc="MIT License">

Copyright(c) 2026 Arenalogic

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</editor-fold> */

#include <vsg/animation/ComputeSkinning.h>
#include <vsg/core/Exception.h>
#include <vsg/state/DescriptorBuffer.h>
#include <vsg/vk/CommandBuffer.h>
#include <vsg/vk/CommandPool.h>
#include <vsg/vk/Context.h>

#include <algorithm>

using namespace vsg;

namespace
{
    constexpr uint32_t s_workgroupSize = 64;

    // the push constants of ComputeSkinning.comp
    struct SkinningSettings
    {
        uint32_t jobCount;
        uint32_t invocationCount;
        uint32_t invocationBase;
        uint32_t strideWords;
        uint32_t positionWord;
        uint32_t normalWord;
    };

    static_assert(sizeof(ComputeSkinning::Job) == 32, "a skin job is 32 bytes on the device");

    // the VkQueueFlags of the family a vsg::CommandBuffer's pool was made for
    VkQueueFlags queueFlagsOf(const CommandBuffer& commandBuffer)
    {
        const CommandPool* pool = commandBuffer.getCommandPool();
        const Device* device = commandBuffer.getDevice();
        if (!pool || !device) return 0;
        const auto& families = device->getPhysicalDevice()->getQueueFamilyProperties();
        return pool->queueFamilyIndex < families.size() ? families[pool->queueFamilyIndex].queueFlags : 0;
    }
} // namespace

ComputeSkinning::ComputeSkinning()
{
}

uint32_t ComputeSkinning::assignInvocations(Job* in_jobs, size_t count)
{
    uint32_t total = 0;
    for (size_t i = 0; i < count; ++i)
    {
        in_jobs[i].firstInvocation = total;
        total += in_jobs[i].vertexCount;
    }
    return total;
}

void ComputeSkinning::compile(Context& context)
{
    if (_bindPipeline) return; // already compiled

    if (!sourceVertices || !skinVertices || !jointMatrices || !jobs || !posedVertices)
    {
        throw Exception{"Error: vsg::ComputeSkinning::compile(...) needs sourceVertices, skinVertices, jointMatrices, jobs and posedVertices."};
    }
    if (vertexStride == 0 || (vertexStride % 4) != 0 || (positionOffset % 4) != 0 || (normalOffset != noNormal && (normalOffset % 4) != 0))
    {
        throw Exception{"Error: vsg::ComputeSkinning::compile(...) vertexStride must be set, and it and the offsets must be multiples of 4."};
    }

    _device = context.device;

    DescriptorSetLayoutBindings bindings;
    for (uint32_t binding = 0; binding < 5; ++binding)
    {
        bindings.push_back(VkDescriptorSetLayoutBinding{binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    }
    auto descriptorSetLayout = DescriptorSetLayout::create(bindings);

    PushConstantRanges pushConstantRanges{{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SkinningSettings)}};
    _pipelineLayout = PipelineLayout::create(DescriptorSetLayouts{descriptorSetLayout}, pushConstantRanges);

    if (!shaderStage) shaderStage = ShaderStage::create(VK_SHADER_STAGE_COMPUTE_BIT, "main", spirv());

    auto pipeline = ComputePipeline::create(_pipelineLayout, shaderStage);
    _bindPipeline = BindComputePipeline::create(pipeline);

    Descriptors descriptors{
        DescriptorBuffer::create(BufferInfoList{sourceVertices}, 0, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        DescriptorBuffer::create(BufferInfoList{skinVertices}, 1, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        DescriptorBuffer::create(BufferInfoList{jointMatrices}, 2, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        DescriptorBuffer::create(BufferInfoList{jobs}, 3, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        DescriptorBuffer::create(BufferInfoList{posedVertices}, 4, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)};
    auto descriptorSet = DescriptorSet::create(descriptorSetLayout, descriptors);
    _bindDescriptorSet = BindDescriptorSet::create(VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineLayout, 0, descriptorSet);

    _bindPipeline->compile(context);
    _bindDescriptorSet->compile(context);
}

void ComputeSkinning::consumerBarrier(VkQueueFlags queueFlags, bool accelerationStructures, VkPipelineStageFlags& dstStages, VkAccessFlags& dstAccess)
{
    dstStages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    dstAccess = VK_ACCESS_SHADER_READ_BIT;
    if (accelerationStructures)
    {
        dstStages |= VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        dstAccess |= VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    }
    if (queueFlags & VK_QUEUE_GRAPHICS_BIT)
    {
        dstStages |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
        dstAccess |= VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
    }
}

void ComputeSkinning::recordDispatch(VkCommandBuffer commandBuffer, uint32_t deviceID, VkQueueFlags queueFlags) const
{
    // the x dimension of a dispatch has at least 65535 groups on every device; more posed vertices take several dispatches
    const uint32_t maxInvocationsPerDispatch = 65535 * s_workgroupSize;
    for (uint32_t base = 0; base < invocationCount; base += maxInvocationsPerDispatch)
    {
        const uint32_t invocations = std::min(maxInvocationsPerDispatch, invocationCount - base);
        SkinningSettings settings{jobCount, invocationCount, base, vertexStride / 4, positionOffset / 4, normalOffset == noNormal ? noNormal : normalOffset / 4};
        vkCmdPushConstants(commandBuffer, _pipelineLayout->vk(deviceID), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(settings), &settings);
        vkCmdDispatch(commandBuffer, (invocations + s_workgroupSize - 1) / s_workgroupSize, 1, 1);
        ++dispatchCount;
    }

    // the posed vertices are read by later work of this queue: only stages its family supports
    VkMemoryBarrier memoryBarrier{};
    memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memoryBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    VkPipelineStageFlags dstStages = 0;
    consumerBarrier(queueFlags, _device->getExtensions()->vkCmdBuildAccelerationStructuresKHR != nullptr, dstStages, memoryBarrier.dstAccessMask);
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dstStages, 0, 1, &memoryBarrier, 0, nullptr, 0, nullptr);
    lastBarrierDstStages = dstStages;
    lastBarrierDstAccess = memoryBarrier.dstAccessMask;
}

void ComputeSkinning::record(CommandBuffer& commandBuffer) const
{
    if (!_bindPipeline || jobCount == 0 || invocationCount == 0) return;

    if (commandBuffer.state)
    {
        // recorded within a RecordTraversal: keep the State's tracking of bound pipelines current
        _bindPipeline->record(commandBuffer);
        _bindDescriptorSet->record(commandBuffer);
        recordDispatch(commandBuffer, commandBuffer.deviceID, queueFlagsOf(commandBuffer));
    }
    else
    {
        record(commandBuffer.vk(), commandBuffer.deviceID, queueFlagsOf(commandBuffer));
    }
}

void ComputeSkinning::record(VkCommandBuffer commandBuffer, uint32_t deviceID, VkQueueFlags queueFlags) const
{
    if (!_bindPipeline || jobCount == 0 || invocationCount == 0) return;

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, _bindPipeline->pipeline->vk(deviceID));
    VkDescriptorSet descriptorSet = _bindDescriptorSet->descriptorSet->vk(deviceID);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineLayout->vk(deviceID), 0, 1, &descriptorSet, 0, nullptr);
    recordDispatch(commandBuffer, deviceID, queueFlags);
}
