// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

#pragma once

typedef float floats8 __attribute__((ext_vector_type(8)));
typedef int lanes __attribute__((ext_vector_type(8)));
typedef uint8_t bytes8 __attribute__((ext_vector_type(8), aligned(1)));
typedef _Float16 halves16 __attribute__((ext_vector_type(16)));
typedef uint8_t bytes16 __attribute__((ext_vector_type(16)));
typedef uint16_t words __attribute__((ext_vector_type(8)));
