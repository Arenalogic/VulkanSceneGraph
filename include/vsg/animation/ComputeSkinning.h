#pragma once

/* <editor-fold desc="MIT License">

Copyright(c) 2026 Arenalogic

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</editor-fold> */

#include <vsg/commands/Command.h>
#include <vsg/state/BindDescriptorSet.h>
#include <vsg/state/BufferInfo.h>
#include <vsg/state/ComputePipeline.h>
#include <vsg/state/DescriptorSet.h>

namespace vsg
{

    /// ComputeSkinning poses skinned vertices in a compute pass and writes them to a vertex buffer, so that everything reading that
    /// buffer sees the posed mesh: rasterization and acceleration structure builds alike. Skinning in a vertex shader (as the
    /// stock skinned meshes do) is invisible to ray tracing.
    ///
    /// All inputs are storage buffers bound whole; the jobs index into them, so every instance of every mesh poses in one dispatch:
    ///   sourceVertices  the stored vertices, vertexStride bytes each: three floats of position at positionOffset and, unless
    ///                   normalOffset is noNormal, three floats of normal at normalOffset; stride and offsets multiples of 4
    ///   skinVertices    16 byte skin records, uint16 joints[4] and uint16 weights[4] where a weight is its value / 65535 (the four
    ///                   of a vertex sum to 65535); a mesh's records are consecutive, the first at the job's firstSkinRecord
    ///   jointMatrices   the joint palette, one buffer shared by every instance: a row-major 3x4 float matrix (48 bytes) per joint,
    ///                   taking a stored point to its posed place
    ///   jobs            one Job (32 bytes) per posed range
    /// Output: posedVertices from posedFirstVertex, in the layout of sourceVertices. A posed position is the weighted sum of the
    /// four joint matrices applied to the stored position; the normal turns by the same sum's 3x3 and is made unit again;
    /// every other word of the vertex is copied unchanged. sourceVertices and posedVertices may be the same buffer.
    ///
    /// The dispatch runs one invocation per posed vertex over the prefix sum of the jobs' vertex counts (Job::firstInvocation,
    /// filled by assignInvocations()), so a 2000 vertex mesh beside small ones costs its vertices, not jobs x the largest count.
    /// The shader ships as SPIR-V (spirv()); no GLSL compiler is needed at run time.
    ///
    /// record() ends with a barrier that makes the posed vertices visible to the later work of the same queue that reads them:
    /// compute shaders and, on a device that builds them, acceleration structure builds; vertex input only where the queue family
    /// the command buffer is recorded for supports graphics (consumerBarrier()). A barrier names only stages its queue family
    /// supports, so the pass may be recorded on a compute-only family; readers on another queue synchronise with a semaphore.
    /// Writes to jointMatrices and jobs before record() are the caller's to synchronise.
    class VSG_DECLSPEC ComputeSkinning : public Inherit<Command, ComputeSkinning>
    {
    public:
        ComputeSkinning();

        static constexpr uint32_t noNormal = 0xFFFFFFFF;

        /// bytes per vertex of sourceVertices and posedVertices; must be set (compile() refuses 0)
        uint32_t vertexStride = 0;
        uint32_t positionOffset = 0;
        uint32_t normalOffset = noNormal;

        /// a skin job, as the jobs buffer holds it
        struct Job
        {
            uint32_t firstVertex = 0;      ///< the stored mesh's first vertex in sourceVertices
            uint32_t vertexCount = 0;
            uint32_t posedFirstVertex = 0; ///< the posed range's first vertex in posedVertices
            uint32_t paletteBase = 0;      ///< the instance's first joint in jointMatrices
            uint32_t firstSkinRecord = 0;  ///< the stored mesh's first record in skinVertices
            uint32_t firstInvocation = 0;  ///< the sum of vertexCount over the jobs before this one, see assignInvocations()
            uint32_t reserved[2] = {0, 0};
        };

        /// fill firstInvocation of count jobs with the prefix sum of their vertex counts; returns the total, the invocationCount to record
        static uint32_t assignInvocations(Job* jobs, size_t count);

        ref_ptr<BufferInfo> sourceVertices;
        ref_ptr<BufferInfo> skinVertices;
        ref_ptr<BufferInfo> jointMatrices;
        ref_ptr<BufferInfo> jobs;
        ref_ptr<BufferInfo> posedVertices;

        /// number of jobs and of posed vertices (the sum of their vertexCount) record() dispatches
        uint32_t jobCount = 0;
        uint32_t invocationCount = 0;

        /// the SPIR-V of the pass's compute shader (SPIR-V 1.0), compiled from src/vsg/animation/shaders/ComputeSkinning.comp
        static const std::vector<uint32_t>& spirv();

        /// the compute shader; when not set compile() makes it from spirv(). One stage can serve several ComputeSkinning.
        ref_ptr<ShaderStage> shaderStage;

        void compile(Context& context) override;
        void record(CommandBuffer& commandBuffer) const override;

        /// record into a command buffer of the caller's own, without a vsg::CommandBuffer. queueFlags are the VkQueueFlags of the
        /// queue family the command buffer's pool was made for: the closing barrier names only stages that family supports.
        void record(VkCommandBuffer commandBuffer, uint32_t deviceID, VkQueueFlags queueFlags) const;

        /// number of dispatches recorded so far
        mutable uint64_t dispatchCount = 0;

        /// the destination stages and accesses of the closing barrier on a queue family of queueFlags (0: not known, taken as a
        /// compute-only family, valid wherever the dispatch can run): compute shaders always, acceleration structure builds when
        /// accelerationStructures, vertex input only with VK_QUEUE_GRAPHICS_BIT.
        static void consumerBarrier(VkQueueFlags queueFlags, bool accelerationStructures, VkPipelineStageFlags& dstStages, VkAccessFlags& dstAccess);

        /// the destination stages and accesses of the last closing barrier record() made
        mutable VkPipelineStageFlags lastBarrierDstStages = 0;
        mutable VkAccessFlags lastBarrierDstAccess = 0;

    protected:
        void recordDispatch(VkCommandBuffer commandBuffer, uint32_t deviceID, VkQueueFlags queueFlags) const;

        ref_ptr<Device> _device;
        ref_ptr<PipelineLayout> _pipelineLayout;
        ref_ptr<BindComputePipeline> _bindPipeline;
        ref_ptr<BindDescriptorSet> _bindDescriptorSet;
    };
    VSG_type_name(vsg::ComputeSkinning);

} // namespace vsg
