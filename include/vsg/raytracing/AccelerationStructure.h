#pragma once

/* <editor-fold desc="MIT License">

Copyright(c) 2019 Thomas Hogarth

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</editor-fold> */

#include <vsg/core/Value.h>
#include <vsg/maths/mat4.h>
#include <vsg/state/BufferInfo.h>
#include <vsg/state/Descriptor.h>
#include <vsg/vk/DeviceMemory.h>
#include <vsg/vk/MemoryBufferPools.h>

namespace vsg
{
    // forward declare
    class CommandBuffer;

    /// AccelerationStructure is a base class for top/bottom level acceleration structure classes.
    ///
    /// compile() sizes the structure, creates it and, unless compileAddsBuildCommand is false, adds a BuildAccelerationStructureCommand
    /// to the Context. With compileAddsBuildCommand false the caller builds it, typically many structures at once with an
    /// AccelerationStructureBuilder, which also refits structures built with VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR and
    /// compacts those built with VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR.
    ///
    /// An engine that places structures in memory of its own (an arena it budgets) works in two steps instead of compile():
    /// computeBuildSizes() gives requiredStorageSize(); the engine reserves that many bytes, aligned to storageAlignment, and hands the
    /// range to allocate(). Neither needs a Context.
    class VSG_DECLSPEC AccelerationStructure : public Inherit<Object, AccelerationStructure>
    {
    public:
        AccelerationStructure(VkAccelerationStructureTypeKHR type, Device* device);

        /// VkAccelerationStructureCreateInfoKHR::offset must be a multiple of 256
        static constexpr VkDeviceSize storageAlignment = 256;

        /// VkBuildAccelerationStructureFlagsKHR used by every build of the structure, set before compile() or computeBuildSizes().
        VkBuildAccelerationStructureFlagsKHR buildFlags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;

        /// when set, compile() and recordCompaction() without a storage reserve the structure's storage from these pools (an arena of
        /// large buffers) rather than a buffer and memory of its own.
        ref_ptr<MemoryBufferPools> memoryPools;

        /// add a BuildAccelerationStructureCommand to the Context in compile(); false when an AccelerationStructureBuilder builds the structure.
        bool compileAddsBuildCommand = true;

        virtual void compile(Context& context);

        /// query the sizes of the structure, its build scratch and its update scratch for the geometry as it is now, and fill buildRangeInfos().
        /// Called again after the geometry's addresses or counts change.
        virtual void computeBuildSizes(Device* device);

        /// create the structure in storage, a range of requiredStorageSize() bytes or more at an offset that is a multiple of storageAlignment
        /// of a buffer with VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR; the structure keeps the range. Without storage the range
        /// comes from memoryPools or a buffer of its own. A structure created before is replaced, and its storage released.
        void allocate(Device* device, ref_ptr<BufferInfo> storage = {});

        operator VkAccelerationStructureKHR() const { return _accelerationStructure; }
        operator VkAccelerationStructureBuildGeometryInfoKHR() const { return _accelerationStructureBuildGeometryInfo; }

        VkAccelerationStructureKHR vk() const { return _accelerationStructure; }

        /// device address of the structure, as VkAccelerationStructureInstanceKHR::accelerationStructureReference wants it.
        uint64_t handle() const { return _handle; }

        VkDeviceSize requiredStorageSize() const { return _requiredStorageSize; }
        VkDeviceSize requiredScratchSize() const { return _requiredBuildScratchSize; }
        VkDeviceSize requiredUpdateScratchSize() const { return _requiredUpdateScratchSize; }

        /// bytes of device memory the structure occupies
        VkDeviceSize storageSize() const { return _storage ? _storage->range : 0; }

        /// bytes the structure was created with (VkAccelerationStructureCreateInfoKHR::size): requiredStorageSize() at allocate(),
        /// the compacted size after recordCompaction(); 0 before allocate()
        VkDeviceSize capacity() const { return _accelerationStructure ? _accelerationStructureInfo.size : 0; }

        /// true when a full build (VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR) of the geometry as computeBuildSizes() last sized it
        /// fits the structure as created: Vulkan builds only into a destination of accelerationStructureSize bytes or more. A grown
        /// geometry, or a compacted structure, may not fit; the caller then calls allocate() with storage of requiredStorageSize().
        bool buildFits() const { return _accelerationStructure && _requiredStorageSize <= capacity(); }

        /// the storage range of the structure
        const BufferInfo* storage() const { return _storage; }

        /// the build info for a build (VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR) or a refit in place (VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR);
        /// scratchData is left for the caller.
        VkAccelerationStructureBuildGeometryInfoKHR buildGeometryInfo(VkBuildAccelerationStructureModeKHR mode) const;

        /// one VkAccelerationStructureBuildRangeInfoKHR per geometry
        const std::vector<VkAccelerationStructureBuildRangeInfoKHR>& buildRangeInfos() const { return _buildRangeInfos; }

        /// true once the structure has been built at least once (set by AccelerationStructureBuilder), an update needs a built structure.
        bool built = false;

        /// note a recorded build (update false) or refit (update true): a build remembers its build description (describeBuild()),
        /// everything about it a refit may not change
        void markBuilt(bool update);

        /// true when the next build may refit the structure in place: it was built with VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR
        /// and its build description is still the one of that build. Vulkan refits a structure only with the same build flags, the
        /// same geometries of the same types and flags, the same primitive counts and, for triangles, the same vertex format, vertex
        /// range (maxVertex), index type and index values, and the same presence of a transform; only positions (and for a top level
        /// structure the instances' contents) may change. Anything else makes the structure one to build again: an
        /// AccelerationStructureBuilder in update mode then builds it, and counts that as a refused refit.
        /// The index values are identified by where they are (address) and their count, and by
        /// AccelerationGeometry::topologyRevision for values rewritten in place.
        virtual bool updatable() const;

        /// the build description: the words a refit must find unchanged (see updatable())
        virtual void describeBuild(std::vector<uint64_t>& description) const;

        /// record the copy of the structure into new storage of compactedSize bytes (VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR) and
        /// make the copy the structure: vk(), handle() and storage() change. The new storage is the given range (compactedSize bytes or more,
        /// aligned as for allocate()) or, without one, comes from memoryPools or a buffer of its own. The previous structure and storage stay
        /// until releaseRetired(), which the caller calls once the command buffer has completed. A structure that is compacted can no longer
        /// be updated unless it was built with ALLOW_UPDATE as well.
        void recordCompaction(VkCommandBuffer commandBuffer, VkDeviceSize compactedSize, ref_ptr<BufferInfo> storage = {});
        void recordCompaction(CommandBuffer& commandBuffer, VkDeviceSize compactedSize);

        /// destroy the structures replaced by recordCompaction()
        void releaseRetired();

    protected:
        ~AccelerationStructure() override;

        /// create a structure of size bytes in storage, which is reserved first from memoryPools or a buffer of its own when empty
        void createStructure(Device* device, VkDeviceSize size, VkAccelerationStructureKHR& structure, ref_ptr<BufferInfo>& storage, uint64_t& handle);

        VkAccelerationStructureKHR _accelerationStructure;
        VkAccelerationStructureCreateInfoKHR _accelerationStructureInfo;
        std::vector<uint32_t> _geometryPrimitiveCounts;
        std::vector<VkAccelerationStructureBuildRangeInfoKHR> _buildRangeInfos;
        VkAccelerationStructureBuildGeometryInfoKHR _accelerationStructureBuildGeometryInfo;
        ref_ptr<BufferInfo> _storage;
        uint64_t _handle = 0;
        VkDeviceSize _requiredStorageSize = 0;
        VkDeviceSize _requiredBuildScratchSize;
        VkDeviceSize _requiredUpdateScratchSize = 0;
        std::vector<uint64_t> _builtDescription;

        struct Retired
        {
            VkAccelerationStructureKHR structure;
            ref_ptr<BufferInfo> storage;
        };
        std::vector<Retired> _retired;

        ref_ptr<Device> _device;
    };
    VSG_type_name(vsg::AccelerationStructure);

    using AccelerationStructures = std::vector<ref_ptr<AccelerationStructure>>;

} // namespace vsg
