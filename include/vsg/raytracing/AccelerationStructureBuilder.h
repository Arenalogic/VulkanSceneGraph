#pragma once

/* <editor-fold desc="MIT License">

Copyright(c) 2026 Arenalogic

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</editor-fold> */

#include <vsg/raytracing/AccelerationStructure.h>
#include <vsg/state/QueryPool.h>
#include <vsg/vk/MemoryBufferPools.h>

namespace vsg
{

    /// AccelerationStructureBuilder records the builds, refits and compactions of many acceleration structures into a command buffer.
    ///
    /// record() issues ONE vkCmdBuildAccelerationStructuresKHR for all the structures it is given, each with its own range of one shared
    /// scratch buffer, followed by one barrier. The scratch buffer is kept and grows to the largest batch, so a builder serves one
    /// command buffer at a time: use one builder per frame in flight, or wait for the last command buffer before a record() that needs
    /// more scratch than scratchSize() (scratchSizeFor() says how much a record() will need).
    /// The structures are compiled with compileAddsBuildCommand = false; which structures exist and when they are built stays with the caller.
    ///
    /// Every record call has a form taking a VkCommandBuffer, for engines that record their own command buffers without a vsg::CommandBuffer.
    class VSG_DECLSPEC AccelerationStructureBuilder : public Inherit<Object, AccelerationStructureBuilder>
    {
    public:
        /// scratch memory comes from in_memoryPools when given, else from a buffer of its own
        explicit AccelerationStructureBuilder(Device* in_device, ref_ptr<MemoryBufferPools> in_memoryPools = {});

        ref_ptr<Device> device;
        ref_ptr<MemoryBufferPools> memoryPools;

        /// bytes of scratch a record() of these structures in this mode needs
        VkDeviceSize scratchSizeFor(const AccelerationStructures& structures, VkBuildAccelerationStructureModeKHR mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR) const;

        /// record one batched build (VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR) or refit in place (VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR)
        /// of all structures, then a barrier that makes the structures visible to later builds and to shaders.
        /// In update mode a structure that is updatable() is refitted and any other one is built (counted in
        /// structureUpdateRefusedCount when it was built before with ALLOW_UPDATE).
        /// A structure to build whose storage is too small for the build (not AccelerationStructure::buildFits(): its geometry grew,
        /// or it was compacted) is not recorded at all: it is refused, listed in refused() and counted in structureBuildRefusedCount,
        /// and keeps what it held. The caller allocates it storage that fits (computeBuildSizes(), allocate()) and records it again.
        /// Returns the number of structures refused.
        size_t record(VkCommandBuffer commandBuffer, const AccelerationStructures& structures, VkBuildAccelerationStructureModeKHR mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR);
        size_t record(CommandBuffer& commandBuffer, const AccelerationStructures& structures, VkBuildAccelerationStructureModeKHR mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR);

        /// the structures the last record() refused because their storage was too small for a build
        const AccelerationStructures& refused() const { return _refused; }

        /// record the query of the compacted sizes of structures built with VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR
        void recordCompactedSizeQuery(VkCommandBuffer commandBuffer, const AccelerationStructures& structures);
        void recordCompactedSizeQuery(CommandBuffer& commandBuffer, const AccelerationStructures& structures);

        /// compacted sizes of the structures of the last recordCompactedSizeQuery(), in the same order; read once the command buffer has completed.
        std::vector<VkDeviceSize> compactedSizes() const;

        /// record the compaction of each structure to its compacted size, see AccelerationStructure::recordCompaction(), then a barrier.
        /// storages, when given, holds one range per structure for its compacted copy.
        void recordCompaction(VkCommandBuffer commandBuffer, const AccelerationStructures& structures, const std::vector<VkDeviceSize>& sizes, const BufferInfoList& storages = {});
        void recordCompaction(CommandBuffer& commandBuffer, const AccelerationStructures& structures, const std::vector<VkDeviceSize>& sizes);

        /// number of vkCmdBuildAccelerationStructuresKHR recorded so far
        uint64_t buildCommandCount = 0;

        /// number of structure builds and refits recorded so far, and of those the refits
        uint64_t structureBuildCount = 0;
        uint64_t structureUpdateCount = 0;

        /// number of structures asked to refit (update mode, built before with ALLOW_UPDATE) that were built again instead, because
        /// something a refit may not change had changed (AccelerationStructure::updatable())
        uint64_t structureUpdateRefusedCount = 0;

        /// number of structures record() refused to build because their storage was smaller than the build needs
        uint64_t structureBuildRefusedCount = 0;

        /// bytes of the scratch buffer
        VkDeviceSize scratchSize() const { return _scratch ? _scratch->range : 0; }

        /// make the scratch buffer at least size bytes now. Several record() calls into one command buffer share the scratch (each
        /// starts at its beginning, one after the other); reserving the largest of them first keeps a later call from replacing
        /// the scratch an earlier one in the same command buffer still uses. A larger scratch replaces the old one at once:
        /// call it when no command buffer that used the builder is pending.
        void reserveScratch(VkDeviceSize size);

    protected:

        VkDeviceSize _scratchAlignment = 256;
        ref_ptr<BufferInfo> _scratch;
        ref_ptr<QueryPool> _queryPool;
        uint32_t _queryCount = 0;

        // kept between calls so record() makes no allocations once the batch sizes are known
        std::vector<VkAccelerationStructureBuildGeometryInfoKHR> _buildInfos;
        std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> _rangeInfos;
        std::vector<VkAccelerationStructureKHR> _handles;
        AccelerationStructures _refused;
    };
    VSG_type_name(vsg::AccelerationStructureBuilder);

} // namespace vsg
