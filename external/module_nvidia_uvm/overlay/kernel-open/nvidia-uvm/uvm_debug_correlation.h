// SPDX-License-Identifier: MIT
// Copyright (c) 2026 libumsh contributors.
#ifndef __UVM_DEBUG_CORRELATION_H__
#define __UVM_DEBUG_CORRELATION_H__

struct mm_struct;

void uvm_debug_correlator_record_populate_pageable(struct mm_struct *mm,
                                                   unsigned long long base,
                                                   unsigned long long length);

#endif // __UVM_DEBUG_CORRELATION_H__
