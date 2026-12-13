// Maps the GCC built-ins used by pipnn_dot.hpp to MSVC, so the prototype builds with the same compiler as beam.exe.
#pragma once
#ifdef _MSC_VER
#define _CRT_SECURE_NO_WARNINGS
#define NOMINMAX
#include <immintrin.h>
#include <cstdint>
#include <cmath>
#define __attribute__(x)
#define __restrict__ __restrict
// GCC locality hint 1 -> _MM_HINT_T2
#define __builtin_prefetch(p, rw, loc) _mm_prefetch((const char*)(p), _MM_HINT_T2)
// /arch:AVX2 enables FMA and F16C code generation; MSVC defines only __AVX2__
#ifndef __FMA__
#define __FMA__ 1
#endif
#ifndef __F16C__
#define __F16C__ 1
#endif
#endif
