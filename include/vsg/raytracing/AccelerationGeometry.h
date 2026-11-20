#pragma once

/* <editor-fold desc="MIT License">

Copyright(c) 2019 Thomas Hogarth

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</editor-fold> */

#include <vsg/commands/Command.h>
#include <vsg/core/Value.h>
#include <vsg/maths/mat4.h>
#include <vsg/state/BufferInfo.h>
#include <vsg/state/Descriptor.h>
#include <vsg/vk/DeviceMemory.h>

namespace vsg
{

    /// AccelerationGeometry encapsulates settings for acceleration geometries.
    ///
    /// The triangles come from Data (verts and indices, copied into buffers of the geometry's own at compile),
    /// from ranges of buffers that already hold them (vertexBuffer and indexBuffer, read in place by the build: no copy),
    /// or from device addresses in buffers the caller owns (vertexAddress and indexAddress, read in place as well).
    /// The in-place forms take any vertex layout: the position is read at the start of each vertexStride bytes, so a range of
    /// the vertex buffer a draw binds serves the structure build as it is, and they need no Context: compile(Device*).
    class VSG_DECLSPEC AccelerationGeometry : public Inherit<Object, AccelerationGeometry>
    {
    public:
        AccelerationGeometry();

        void compile(Context& context);

        /// fill the geometry of an in-place form (buffer ranges or device addresses); again after an address changes
        void compile(Device* device);

        operator VkAccelerationStructureGeometryKHR() const { return _geometry; }

        ref_ptr<Data> verts;
        ref_ptr<Data> indices;

        void assignVertices(ref_ptr<vsg::Data> in_vertices);
        void assignIndices(ref_ptr<vsg::Data> in_indices);

        /// vertices in an existing buffer range, its first vertex at vertexBuffer->offset; the buffer needs VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
        /// and VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR.
        ref_ptr<BufferInfo> vertexBuffer;
        uint32_t vertexCount = 0;
        VkDeviceSize vertexStride = 0;
        VkFormat vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;

        /// triangle list indices in an existing buffer range, relative to the first vertex of vertexBuffer; same usage flags as vertexBuffer.
        ref_ptr<BufferInfo> indexBuffer;
        uint32_t indexCount = 0;
        VkIndexType indexType = VK_INDEX_TYPE_UINT32;

        /// VkGeometryFlagsKHR of the geometry
        VkGeometryFlagsKHR geometryFlags = VK_GEOMETRY_OPAQUE_BIT_KHR;

        /// count this up when the index values change where they are (same address, same count): a structure built before is then
        /// built again rather than refitted (a refit may not change the triangles). assignIndices() with new Data counts it up.
        uint32_t topologyRevision = 0;

        void assignVertices(ref_ptr<BufferInfo> in_vertexBuffer, uint32_t in_vertexCount, VkDeviceSize in_vertexStride, VkFormat in_vertexFormat = VK_FORMAT_R32G32B32_SFLOAT);
        void assignIndices(ref_ptr<BufferInfo> in_indexBuffer, uint32_t in_indexCount, VkIndexType in_indexType = VK_INDEX_TYPE_UINT32);

        /// vertices and indices at device addresses of buffers the caller owns and keeps alive while the structure is built or refitted
        /// (same usage flags as vertexBuffer); used when vertexBuffer and indexBuffer are not set.
        VkDeviceAddress vertexAddress = 0;
        VkDeviceAddress indexAddress = 0;

        void assignVertices(VkDeviceAddress in_vertexAddress, uint32_t in_vertexCount, VkDeviceSize in_vertexStride, VkFormat in_vertexFormat = VK_FORMAT_R32G32B32_SFLOAT);
        void assignIndices(VkDeviceAddress in_indexAddress, uint32_t in_indexCount, VkIndexType in_indexType = VK_INDEX_TYPE_UINT32);

        /// true for the in-place forms
        bool inPlace() const { return (vertexBuffer && indexBuffer) || vertexCount != 0; }

        /// number of triangles
        uint32_t primitiveCount() const;

    protected:
        // compiled data
        ref_ptr<BufferInfo> _vertexBuffer;
        ref_ptr<BufferInfo> _indexBuffer;
        VkAccelerationStructureGeometryKHR _geometry;
    };
    VSG_type_name(vsg::AccelerationGeometry);

    using AccelerationGeometries = std::vector<ref_ptr<AccelerationGeometry>>;

} // namespace vsg
