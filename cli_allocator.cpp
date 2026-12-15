/*
 * Copyright 2026 The Khronos Group Inc.
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * At your option, you may choose to accept this material under either:
 *  1. The Apache License, Version 2.0, found at <http://www.apache.org/licenses/LICENSE-2.0>, or
 *  2. The MIT License, found at <http://opensource.org/licenses/MIT>.
 */

// A size-class arena behind the global operator new/delete of the CLI.
//
// The CLI is a short-lived process which makes a large number of small allocations.
// On Apple platforms the system allocator takes a good part of its run time,
// and replacing it the usual way, by exporting operator new/delete from the executable,
// makes dyld patch every use in the shared cache at launch, which costs more than compiling a small shader.
//
// Instead the CLI is linked with only main exported, so the operators below stay private to the executable,
// and the arena is registered as a malloc zone. Registration keeps the two allocators interoperable:
//
//  - A block handed out here and released by a system library
//    (libc++ releasing a string buffer through its own operator delete, say)
//    reaches free(), which asks each registered zone for the owner and finds the arena.
//  - A block obtained from the system and released by the CLI reaches operator delete below,
//    fails the address range test, and goes to free().
//
// Blocks are never returned to the system; they are recycled through per-size-class free lists.
// Requests above MaxArenaAlloc go straight to malloc.

#if defined(__APPLE__)

#include <malloc/malloc.h>
#include <pthread.h>
#include <sys/mman.h>

#include <atomic>
#include <new>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace
{
// Address space reserved for the arena. Pages are committed on first touch.
const size_t ArenaBytes = size_t(1) << 34;
// Granule at which the arena is handed to size classes.
const size_t ChunkShift = 16;
const size_t ChunkBytes = size_t(1) << ChunkShift;
const size_t NumChunks = ArenaBytes >> ChunkShift;
// Largest request served from the arena.
const size_t MaxArenaAlloc = 32768;
const unsigned NumClasses = 87;

struct SizeClass
{
	void *free_list;
	char *bump_cur;
	char *bump_end;
	uint32_t size;
};

struct Arena
{
	malloc_zone_t zone;
	malloc_introspection_t introspect;
	std::atomic_flag lock;
	char *base;
	char *top;
	char *limit;
	SizeClass classes[NumClasses];
	// Size class of the blocks in each chunk.
	uint8_t chunk_class[NumChunks];
};

enum State
{
	StateUninitialized,
	StateReady,
	StateDisabled,
	StateInitializing
};

// Zero-initialized, so usable from static initializers in any order.
Arena arena;
std::atomic<int> arena_state(StateUninitialized);

// Size classes are spaced 16 bytes apart up to 512,
// then 64, 256 and 4096 bytes apart up to 2048, 8192 and 32768 respectively.
inline unsigned class_index(size_t size)
{
	if (size <= 512)
		return unsigned((size + 15) >> 4);
	if (size <= 2048)
		return 32 + unsigned((size - 512 + 63) >> 6);
	if (size <= 8192)
		return 56 + unsigned((size - 2048 + 255) >> 8);
	return 80 + unsigned((size - 8192 + 4095) >> 12);
}

inline uint32_t class_size(unsigned index)
{
	if (index <= 32)
		return index << 4;
	if (index <= 56)
		return 512 + ((index - 32) << 6);
	if (index <= 80)
		return 2048 + ((index - 56) << 8);
	return 8192 + ((index - 80) << 12);
}

inline bool in_arena(const void *ptr)
{
	return size_t(static_cast<const char *>(ptr) - arena.base) < size_t(arena.top - arena.base);
}

inline size_t chunk_of(const void *ptr)
{
	return size_t(static_cast<const char *>(ptr) - arena.base) >> ChunkShift;
}

// The CLI is single threaded, so the lock is only taken once the process has started a second thread;
// until then nothing can race with the caller. It keeps the zone entry points well defined
// should a system library ever release a block from a thread of its own.
struct LockGuard
{
	LockGuard()
	    : locked(pthread_is_threaded_np() != 0)
	{
		if (locked)
		{
			while (arena.lock.test_and_set(std::memory_order_acquire))
			{
			}
		}
	}

	~LockGuard()
	{
		if (locked)
			arena.lock.clear(std::memory_order_release);
	}

	const bool locked;
};

// Gives the class a fresh run of chunks and returns its first block, or null if the arena is exhausted.
// Called with the lock held.
void *refill_class(SizeClass &sc, unsigned index)
{
	const size_t run = sc.size <= ChunkBytes / 8 ? ChunkBytes : ChunkBytes * 4;
	if (size_t(arena.limit - arena.top) < run)
		return nullptr;

	char *start = arena.top;
	const size_t first = chunk_of(start);
	for (size_t i = 0; i < (run >> ChunkShift); i++)
		arena.chunk_class[first + i] = uint8_t(index);
	arena.top += run;
	sc.bump_cur = start + sc.size;
	sc.bump_end = start + (run / sc.size) * sc.size;
	return start;
}

inline void *arena_allocate(size_t size)
{
	const unsigned index = class_index(size ? size : 1);
	SizeClass &sc = arena.classes[index];
	LockGuard guard;
	void *ptr = sc.free_list;
	if (ptr)
	{
		sc.free_list = *static_cast<void **>(ptr);
		return ptr;
	}

	if (sc.bump_cur != sc.bump_end)
	{
		ptr = sc.bump_cur;
		sc.bump_cur += sc.size;
		return ptr;
	}

	return refill_class(sc, index);
}

inline void arena_release(void *ptr)
{
	const size_t chunk = chunk_of(ptr);
	LockGuard guard;
	SizeClass &sc = arena.classes[arena.chunk_class[chunk]];
	*static_cast<void **>(ptr) = sc.free_list;
	sc.free_list = ptr;
}

// Zone entry points. Only size, free and realloc are reached in practice,
// through free(), realloc() and malloc_size() on an arena block.
// Nothing allocates from the zone by name, so those entries defer to malloc.

size_t zone_size(malloc_zone_t *, const void *ptr)
{
	if (!in_arena(ptr))
		return 0;
	return arena.classes[arena.chunk_class[chunk_of(ptr)]].size;
}

void *zone_malloc(malloc_zone_t *, size_t size)
{
	return malloc(size);
}

void *zone_calloc(malloc_zone_t *, size_t count, size_t size)
{
	return calloc(count, size);
}

void *zone_valloc(malloc_zone_t *, size_t size)
{
	return valloc(size);
}

void *zone_memalign(malloc_zone_t *, size_t alignment, size_t size)
{
	void *ptr = nullptr;
	if (posix_memalign(&ptr, alignment, size) != 0)
		return nullptr;
	return ptr;
}

void zone_free(malloc_zone_t *, void *ptr)
{
	if (ptr)
		arena_release(ptr);
}

void zone_free_definite_size(malloc_zone_t *, void *ptr, size_t)
{
	if (ptr)
		arena_release(ptr);
}

void *zone_realloc(malloc_zone_t *zone, void *ptr, size_t size)
{
	void *new_ptr = malloc(size);
	if (!new_ptr)
		return nullptr;

	if (ptr)
	{
		const size_t old_size = zone_size(zone, ptr);
		memcpy(new_ptr, ptr, old_size < size ? old_size : size);
		arena_release(ptr);
	}
	return new_ptr;
}

void zone_destroy(malloc_zone_t *)
{
}

unsigned zone_batch_malloc(malloc_zone_t *, size_t, void **, unsigned)
{
	return 0;
}

void zone_batch_free(malloc_zone_t *, void **blocks, unsigned count)
{
	for (unsigned i = 0; i < count; i++)
		if (blocks[i])
			arena_release(blocks[i]);
}

size_t zone_pressure_relief(malloc_zone_t *, size_t)
{
	return 0;
}

boolean_t zone_claimed_address(malloc_zone_t *, void *ptr)
{
	return in_arena(ptr);
}

kern_return_t introspect_enumerator(task_t, void *, unsigned, vm_address_t, memory_reader_t, vm_range_recorder_t)
{
	return KERN_SUCCESS;
}

size_t introspect_good_size(malloc_zone_t *, size_t size)
{
	return size;
}

boolean_t introspect_check(malloc_zone_t *)
{
	return true;
}

void introspect_print(malloc_zone_t *, boolean_t)
{
}

void introspect_log(malloc_zone_t *, void *)
{
}

void introspect_force_lock(malloc_zone_t *)
{
}

void introspect_force_unlock(malloc_zone_t *)
{
}

void introspect_statistics(malloc_zone_t *, malloc_statistics_t *stats)
{
	memset(stats, 0, sizeof(*stats));
}

boolean_t introspect_zone_locked(malloc_zone_t *)
{
	return false;
}

void introspect_reinit_lock(malloc_zone_t *)
{
}

bool initialize_arena()
{
	void *mem = mmap(nullptr, ArenaBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
	if (mem == MAP_FAILED)
		return false;

	arena.base = arena.top = static_cast<char *>(mem);
	arena.limit = arena.base + ArenaBytes;
	for (unsigned i = 0; i < NumClasses; i++)
		arena.classes[i].size = class_size(i);

	arena.introspect.enumerator = introspect_enumerator;
	arena.introspect.good_size = introspect_good_size;
	arena.introspect.check = introspect_check;
	arena.introspect.print = introspect_print;
	arena.introspect.log = introspect_log;
	arena.introspect.force_lock = introspect_force_lock;
	arena.introspect.force_unlock = introspect_force_unlock;
	arena.introspect.statistics = introspect_statistics;
	arena.introspect.zone_locked = introspect_zone_locked;
	arena.introspect.reinit_lock = introspect_reinit_lock;

	arena.zone.size = zone_size;
	arena.zone.malloc = zone_malloc;
	arena.zone.calloc = zone_calloc;
	arena.zone.valloc = zone_valloc;
	arena.zone.free = zone_free;
	arena.zone.realloc = zone_realloc;
	arena.zone.destroy = zone_destroy;
	arena.zone.zone_name = "spirv-cross-arena";
	arena.zone.batch_malloc = zone_batch_malloc;
	arena.zone.batch_free = zone_batch_free;
	arena.zone.introspect = &arena.introspect;
	// Version 10 covers every entry up to claimed_address.
	arena.zone.version = 10;
	arena.zone.memalign = zone_memalign;
	arena.zone.free_definite_size = zone_free_definite_size;
	arena.zone.pressure_relief = zone_pressure_relief;
	arena.zone.claimed_address = zone_claimed_address;
	malloc_zone_register(&arena.zone);
	return true;
}

__attribute__((noinline)) bool ensure_initialized()
{
	int expected = StateUninitialized;
	if (arena_state.compare_exchange_strong(expected, StateInitializing))
	{
		arena_state.store(initialize_arena() ? StateReady : StateDisabled);
	}
	else
	{
		while (arena_state.load() == StateInitializing)
		{
		}
	}
	return arena_state.load() == StateReady;
}

inline void *allocate(size_t size)
{
	if (size <= MaxArenaAlloc && (arena_state.load(std::memory_order_relaxed) == StateReady || ensure_initialized()))
	{
		void *ptr = arena_allocate(size);
		if (ptr)
			return ptr;
	}
	return malloc(size ? size : 1);
}

inline void deallocate(void *ptr)
{
	if (!ptr)
		return;

	if (in_arena(ptr))
		arena_release(ptr);
	else
		free(ptr);
}

[[noreturn]] void out_of_memory()
{
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
	throw std::bad_alloc();
#else
	abort();
#endif
}
} // namespace

// The over-aligned forms are left to the C++ runtime:
// they are consistent with each other and never mix with the forms below.

void *operator new(size_t size)
{
	void *ptr = allocate(size);
	if (!ptr)
		out_of_memory();
	return ptr;
}

void *operator new[](size_t size)
{
	void *ptr = allocate(size);
	if (!ptr)
		out_of_memory();
	return ptr;
}

void *operator new(size_t size, const std::nothrow_t &) noexcept
{
	return allocate(size);
}

void *operator new[](size_t size, const std::nothrow_t &) noexcept
{
	return allocate(size);
}

void operator delete(void *ptr) noexcept
{
	deallocate(ptr);
}

void operator delete[](void *ptr) noexcept
{
	deallocate(ptr);
}

void operator delete(void *ptr, size_t) noexcept
{
	deallocate(ptr);
}

void operator delete[](void *ptr, size_t) noexcept
{
	deallocate(ptr);
}

void operator delete(void *ptr, const std::nothrow_t &) noexcept
{
	deallocate(ptr);
}

void operator delete[](void *ptr, const std::nothrow_t &) noexcept
{
	deallocate(ptr);
}

#endif // defined(__APPLE__)
