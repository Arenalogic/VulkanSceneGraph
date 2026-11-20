#pragma once

/* <editor-fold desc="MIT License">

Copyright(c) 2018 Robert Osfield

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</editor-fold> */

#include <deque>
#include <functional>
#include <memory>

#include <vsg/core/Object.h>
#include <vsg/state/BufferInfo.h>
#include <vsg/vk/ResourceRequirements.h>

namespace vsg
{

    /// MemoryBufferPools manages a pool of vsg::DeviceMemory and vsg::Buffer that use them.
    /// Methods are provided for getting Buffer from the pool, sharing memory to make better use of device memory.
    ///
    /// Used as an arena: a few large buffers (minimumBufferSize) per usage, each reserveBuffer() a BufferInfo
    /// with an offset into one of them; releasing the BufferInfo returns its range. A BufferInfo whose usage includes
    /// VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT has a device address (BufferInfo::deviceAddress()), so draws
    /// (by offset) and acceleration structure builds (by address) can use the same sub-allocation.
    class VSG_DECLSPEC MemoryBufferPools : public Inherit<Object, MemoryBufferPools>
    {
    public:
        MemoryBufferPools(const std::string& name, ref_ptr<Device> in_device, const ResourceRequirements& in_resourceRequirements = {});

        std::string name;
        ref_ptr<Device> device;
        VkDeviceSize minimumBufferSize = 16 * 1024 * 1024;
        VkDeviceSize minimumDeviceMemorySize = 16 * 1024 * 1024;

        /// Ratio of available device memory that can be allocated.
        /// Ratios less than 1.0 require VK_EXT_memory_budget extension to be supported.
        /// Ratio of 1.0 (or greater) will switch off checks for available memory and keep allocating till Vulkan memory allocations fail.
        double allocatedMemoryLimit = 1.0;

        /// throw vsg::Exception when reserveMemory() fails to allocated memory on device.
        bool throwOutOfDeviceMemoryException = true;

        /// when set, asked before the pools allocate a new block of device memory, with the block's size: false and the pools allocate
        /// nothing (the reserve fails, as for memory the device does not have). An engine that keeps the card within a budget of its own
        /// counts the block here. Called with the pools' lock held: it must not call back into the pools.
        std::function<bool(VkDeviceSize size)> approveAllocation;

        /// when set, told the size of a block approveAllocation() approved that the device then failed to allocate
        std::function<void(VkDeviceSize size)> approvedAllocationFailed;

        /// hint whether the compile traversal should call MemoryBufferPools::reserve(requirements);
        bool compileTraversalUseReserve = true;

        VkDeviceSize computeMemoryTotalAvailable() const;
        VkDeviceSize computeMemoryTotalReserved() const;
        VkDeviceSize computeBufferTotalAvailable() const;
        VkDeviceSize computeBufferTotalReserved() const;

        /// number of vkAllocateMemory allocations held by the pools
        size_t computeDeviceMemoryCount() const;
        /// number of VkBuffer held by the pools
        size_t computeBufferCount() const;

        /// reserve totalSize bytes, aligned to alignment (need not be a power of two, e.g. a vertex stride), from a buffer of the pools.
        /// When bufferUsageFlags includes VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT the buffer's memory is allocated with VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT.
        ref_ptr<BufferInfo> reserveBuffer(VkDeviceSize totalSize, VkDeviceSize alignment, VkBufferUsageFlags bufferUsageFlags, VkSharingMode sharingMode, VkMemoryPropertyFlags memoryProperties);

        /// reserveBuffer() for a buffer shared by several queue families: with VK_SHARING_MODE_CONCURRENT the pooled buffer is made with
        /// queueFamilyIndices, and only a pooled buffer of the same families serves the request. One family, or none, means VK_SHARING_MODE_EXCLUSIVE.
        ref_ptr<BufferInfo> reserveBuffer(VkDeviceSize totalSize, VkDeviceSize alignment, VkBufferUsageFlags bufferUsageFlags, VkSharingMode sharingMode, const std::vector<uint32_t>& queueFamilyIndices, VkMemoryPropertyFlags memoryProperties);

        using DeviceMemoryOffset = std::pair<ref_ptr<DeviceMemory>, VkDeviceSize>;

        /// reserve memory from a DeviceMemory of the pools that has a memory type allowed by memRequirements, all of memoryProperties,
        /// and the same VkMemoryAllocateFlags as a VkMemoryAllocateFlagsInfo in the pNextAllocInfo chain (0 when there is none).
        DeviceMemoryOffset reserveMemory(VkMemoryRequirements memRequirements, VkMemoryPropertyFlags memoryProperties, void* pNextAllocInfo = nullptr);

        VkResult reserve(ResourceRequirements& requirements);

        void report(LogOutput& out) const;

    protected:
        mutable std::mutex _mutex;

        // transfer data settings
        using MemoryPools = std::vector<ref_ptr<DeviceMemory>>;
        MemoryPools memoryPools;

        using BufferPools = std::vector<ref_ptr<Buffer>>;
        BufferPools bufferPools;
    };
    VSG_type_name(vsg::MemoryBufferPools);

} // namespace vsg
