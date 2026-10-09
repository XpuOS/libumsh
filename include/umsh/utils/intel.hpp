#pragma once
#ifdef __UMSH_BACKEND_INTEL

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <emmintrin.h>
#include <immintrin.h>

class MSCManager {
public:
    MSCManager(size_t buffer_size = 16 * 1024 * 1024) {
        m_buffer_size = buffer_size;
        m_buffer = aligned_alloc(CACHE_LINE_SIZE, m_buffer_size);
        memset(m_buffer, 0, m_buffer_size);
    }
    ~MSCManager() {
        free(m_buffer);
    }

    __attribute__((target("clflushopt")))
    void flush(int pattern = 0) {
        memset(m_buffer, pattern, m_buffer_size);
        char* ptr = static_cast<char*>(m_buffer);
        char* end_ptr = ptr + m_buffer_size;

        for (; ptr < end_ptr; ptr += CACHE_LINE_SIZE) {
            _mm_clflushopt(ptr);
        }

        _mm_sfence();
    }

private:
    void* m_buffer;
    size_t m_buffer_size;

    static constexpr size_t CACHE_LINE_SIZE = 64;

};


#endif