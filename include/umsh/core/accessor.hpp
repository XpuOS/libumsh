#pragma once

#include <umsh/types.hpp>
#include <umsh/core/backend_select.hpp>
#include <stdexcept>
#include <type_traits>

namespace umsh {

enum class BatchMode {
    RO = 0,  // Read-Only
    WO,  // Write-Only
    RW  // Read-Write
};

/**
 * @class MemoryAccessor
 * @tparam T The element type stored in memory
 * @tparam CoreType The specific Core implementation (defaults to the selected PlatformCore)
 */
template <typename T, typename CoreType = core::PlatformCore>
class MemoryAccessor {
public:
    class BatchGuard;
    class ElementProxy;

    MemoryAccessor(SharedMemory& mem, CoreType& core,
                   access::AccessMethod method, access::FlushScope scope = access::FlushScope::None)
        : m_mem(mem), m_core(core), m_method(method), 
          m_scope(scope), m_in_batch(false),
          m_active_flush(method == access::AccessMethod::Flush),
          m_batch_mode(BatchMode::RW) {
        if (!mem.host_ptr) {
            throw std::runtime_error("SharedMemory host_ptr is null");
        }
        if (m_method == access::AccessMethod::Bypass) {
            throw std::runtime_error("BYPASS mode does not supported.");
        }
        m_data = static_cast<T*>(mem.host_ptr);
        m_count = mem.size / sizeof(T);
    }

    /// Unchecked in release builds; use at() for an always-checked access.
    ElementProxy operator[](size_t index) {
#ifndef NDEBUG
        if (index >= m_count) {
            throw std::out_of_range("MemoryAccessor index out of range");
        }
#endif
        return ElementProxy(*this, index);
    }

    /// Checked index access in all build modes.
    ElementProxy at(size_t index) {
        if (index >= m_count) {
            throw std::out_of_range("MemoryAccessor index out of range");
        }
        return ElementProxy(*this, index);
    }

    BatchGuard batch_scope(BatchMode mode = BatchMode::RW) {
        return BatchGuard(*this, mode);
    }

    size_t size() const { return m_count; }
    T* data() { return m_data; }

private:
    decltype(auto) get_core_ref() const {
        if constexpr (std::is_pointer_v<CoreType>) {
            return *m_core;
        } else if constexpr (requires { m_core.operator->(); }) {
            return *m_core;
        } else {
            return m_core;
        }
    }

public:
    class ElementProxy {
    private:
        MemoryAccessor& m_accessor;
        size_t m_index;
        T* m_elem_ptr;

    public:
        // Use always_inline to ensure the proxy overhead evaporates
        __attribute__((always_inline))
        ElementProxy(MemoryAccessor& accessor, size_t index)
            : m_accessor(accessor), m_index(index) {
            m_elem_ptr = m_accessor.m_data + index;
        }

        __attribute__((always_inline))
        operator T() const {
            if (m_accessor.m_in_batch && (m_accessor.m_batch_mode == BatchMode::WO)) {
                throw std::runtime_error("Attempted to read in a write-only batch scope.");
            }

            if (m_accessor.m_active_flush) {
                m_accessor.get_core_ref().invalidate_for_read(m_elem_ptr, sizeof(T), m_accessor.m_scope);
                UDLOG(INFO) << "Invalidated element at index " << m_index;
            }

            return *m_elem_ptr;
        }

        __attribute__((always_inline))
        ElementProxy& operator=(const T& val) {
            if (m_accessor.m_in_batch && (m_accessor.m_batch_mode == BatchMode::RO)) {
                throw std::runtime_error("Attempted to write in a read-only batch scope.");
            }

            *m_elem_ptr = val;

            if (m_accessor.m_active_flush) {
                m_accessor.get_core_ref().flush_for_write(m_elem_ptr, sizeof(T), m_accessor.m_scope);
                UDLOG(INFO) << "Flushed element at index " << m_index;
            }

            return *this;
        }
        
        // Support a[i] = a[j]
        __attribute__((always_inline))
        ElementProxy& operator=(const ElementProxy& other) {
            T val = other; 
            return *this = val;
        }
    };

    class BatchGuard {
    private:
        MemoryAccessor& m_accessor;
        bool m_active;
        BatchMode m_mode;
        bool m_previous_in_batch;
        bool m_previous_active_flush;
        BatchMode m_previous_batch_mode;

    public:
        BatchGuard(MemoryAccessor& accessor, BatchMode mode)
            : m_accessor(accessor), m_active(true), m_mode(mode),
              m_previous_in_batch(accessor.m_in_batch),
              m_previous_active_flush(accessor.m_active_flush),
              m_previous_batch_mode(accessor.m_batch_mode) {
            if ((m_mode != BatchMode::WO) && m_accessor.m_method == access::AccessMethod::Flush) {
                m_accessor.get_core_ref().invalidate_for_read(m_accessor.m_data, m_accessor.m_mem.size, m_accessor.m_scope);
                // UDLOG(INFO) << "Batch invalidate completed for size " << m_accessor.m_mem.size;
            }
            m_accessor.m_in_batch = true;
            m_accessor.m_active_flush = false;
            m_accessor.m_batch_mode = m_mode;
        }

        ~BatchGuard() {
            if (!m_active) return;
            if ((m_mode != BatchMode::RO) && m_accessor.m_method == access::AccessMethod::Flush) {
                m_accessor.get_core_ref().flush_for_write(m_accessor.m_data, m_accessor.m_mem.size, m_accessor.m_scope);
                // UDLOG(INFO) << "Batch flush completed for size " << m_accessor.m_mem.size;
            }
            m_accessor.m_in_batch = m_previous_in_batch;
            m_accessor.m_active_flush = m_previous_active_flush;
            m_accessor.m_batch_mode = m_previous_batch_mode;
        }

        BatchGuard(const BatchGuard&) = delete;
        BatchGuard& operator=(const BatchGuard&) = delete;

        BatchGuard(BatchGuard&& other) noexcept
            : m_accessor(other.m_accessor), m_active(other.m_active),
              m_mode(other.m_mode),
              m_previous_in_batch(other.m_previous_in_batch),
              m_previous_active_flush(other.m_previous_active_flush),
              m_previous_batch_mode(other.m_previous_batch_mode) {
            other.m_active = false;
        }
    };

private:
    SharedMemory& m_mem;
    CoreType& m_core; // Storing concrete reference
    access::AccessMethod m_method;
    access::FlushScope m_scope;
    bool m_in_batch;
    bool m_active_flush;
    BatchMode m_batch_mode;

    T* m_data;
    size_t m_count;

    friend class ElementProxy;
    friend class BatchGuard;
};

}  // namespace umsh
