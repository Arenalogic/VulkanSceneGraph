#pragma once

/* <editor-fold desc="MIT License">

Copyright(c) 2019 Thomas Hogarth

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</editor-fold> */

#include <vsg/core/Array.h>
#include <vsg/core/Value.h>
#include <vsg/raytracing/AccelerationStructure.h>
#include <vsg/raytracing/BottomLevelAccelerationStructure.h>

namespace vsg
{

    // VkGeometryInstance encapsulates the VkAccelerationStructureInstanceKHR settings.
    // This structure is required to populate the top level structures instance buffer and is essentially the same as VkAccelerationStructureInstanceKHR
    // https://www.khronos.org/registry/vulkan/specs/1.1-extensions/html/chap33.html#acceleration-structure
    struct VkGeometryInstance
    {
        float transform[12];                  // transform matrix
        uint32_t instanceId : 24;             // id available in shader as gl_InstanceCustomIndexNV in shader
        uint32_t mask : 8;                    // mask used with rayMask for culling
        uint32_t instanceOffset : 24;         // offset into shader binding table for shaders
        uint32_t flags : 8;                   // VkGeometryInstanceFlagBitsNV
        uint64_t accelerationStructureHandle; // handle to bottomlevel acceleration structure
    };
    VSG_value(VkGeometryInstanceValue, VkGeometryInstance);
    VSG_array(VkGeometryInstanceArray, VkGeometryInstance);

    /// GeometryInstance is an instance of a bottom level acceleration structure reference by a top level acceleration structure
    class VSG_DECLSPEC GeometryInstance : public Inherit<Object, GeometryInstance>
    {
    public:
        GeometryInstance();

        operator VkGeometryInstance() const
        {
            VkGeometryInstance inst;
            inst.instanceId = id;
            inst.mask = mask;
            inst.instanceOffset = shaderOffset;
            inst.flags = flags;
            inst.accelerationStructureHandle = accelerationStructure->handle();

            inst.transform[0] = transform[0][0];
            inst.transform[1] = transform[1][0];
            inst.transform[2] = transform[2][0];
            inst.transform[3] = transform[3][0];

            inst.transform[4] = transform[0][1];
            inst.transform[5] = transform[1][1];
            inst.transform[6] = transform[2][1];
            inst.transform[7] = transform[3][1];

            inst.transform[8] = transform[0][2];
            inst.transform[9] = transform[1][2];
            inst.transform[10] = transform[2][2];
            inst.transform[11] = transform[3][2];

            return inst;
        }

        mat4 transform;
        uint32_t id;
        uint32_t mask;
        uint32_t shaderOffset;
        uint32_t flags;
        ref_ptr<BottomLevelAccelerationStructure> accelerationStructure;
    };
    VSG_type_name(vsg::GeometryInstance);

    using GeometryInstances = std::vector<ref_ptr<GeometryInstance>>;

    /// TopLevelAccelerationStructure encapsulates the set up of the top level acceleration structure containing an array of VkGeometryInstance
    class VSG_DECLSPEC TopLevelAccelerationStructure : public Inherit<AccelerationStructure, TopLevelAccelerationStructure>
    {
    public:
        explicit TopLevelAccelerationStructure(Device* device);

        void compile(Context& context) override;

        GeometryInstances geometryInstances;

        /// instances already in a device buffer, one VkAccelerationStructureInstanceKHR (64 bytes) each, read in place by the build (no copy),
        /// so one instance table can feed raster and rays. Used instead of geometryInstances; the buffer needs
        /// VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT and VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR and an offset
        /// that is a multiple of 16.
        ref_ptr<BufferInfo> instanceBuffer;

        /// the same, at a device address of a buffer the caller owns; used when instanceBuffer is not set. Settable between builds
        /// (setInstanceAddress()) when the caller's table moves.
        VkDeviceAddress instanceAddress = 0;
        void setInstanceAddress(VkDeviceAddress address);

        /// the largest number of instances the structure is created for, with instanceBuffer or instanceAddress
        uint32_t maxInstanceCount = 0;

        /// the number of instances the next build reads, at most maxInstanceCount. With buildFlags including
        /// VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR an AccelerationStructureBuilder in update mode refits the structure
        /// while the count stays the one it was built with (the instances' transforms, masks and structures may change),
        /// and builds it again when the count changes.
        void setInstanceCount(uint32_t count);
        uint32_t instanceCount() const { return _buildRangeInfos.empty() ? 0 : _buildRangeInfos[0].primitiveCount; }

        /// size the structure for maxInstanceCount instances read in place; needs no Context
        void computeBuildSizes(Device* device) override;

        /// the base description and the instance geometry's type, flags and arrayOfPointers (the instances' contents and their
        /// address may change in a refit)
        void describeBuild(std::vector<uint64_t>& description) const override;

    protected:
        // compiled data
        ref_ptr<VkGeometryInstanceArray> _instances;
        ref_ptr<Buffer> _instanceBuffer;
        VkAccelerationStructureGeometryKHR _vkGeometry{};
    };
    VSG_type_name(vsg::TopLevelAccelerationStructure);

} // namespace vsg
