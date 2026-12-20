/*******************************************************************************
 * \file cg_random.h
 *
 * \brief Counter-based random numbers that do not depend on the MPI layout.
 *
 * GADGET-4's get_random_number() draws from one GSL stream per MPI rank
 * (seeded 42 + ThisTask) in the order that rank visits its particles, so the
 * same particle receives a different number whenever the number of ranks or
 * the domain decomposition changes.  The functions here instead hash a tuple
 * (key, global step, counter, stream) with SplitMix64: the result depends only
 * on the particle and the decision, never on which rank makes it.
 *
 *   key      a stable identifier: a gas or star particle ID, or a dust
 *            particle's RngKey
 *   step     All.NumCurrentTiStep (the same on every rank)
 *   counter  distinguishes several draws for one key within one step
 *   stream   a constant per kind of decision, so that different decisions
 *            never share a number
 *
 * The runtime parameter RandomSeed (optional, default 0) is mixed into the
 * stream; seed 0 leaves every stream unchanged, so the stellar feedback draws
 * of earlier runs are reproduced exactly.  Different seeds give statistically
 * independent realizations of the same setup at any number of ranks.
 *
 * Rounding differences from a different summation order (domain
 * decomposition, tree walks, MPI reductions) remain, so runs on different
 * numbers of ranks still diverge chaotically over time; only the random
 * decisions themselves are made layout independent.
 *******************************************************************************/

#ifndef CG_RANDOM_H
#define CG_RANDOM_H

#include <cstdint>

namespace cg_random
{
inline std::uint64_t splitmix64(std::uint64_t x)
{
  x += UINT64_C(0x9e3779b97f4a7c15);
  x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
  return x ^ (x >> 31);
}

/*! Mixes the four tuple components independently and then sequentially
 *  (identical to the stellar feedback RNG, which predates this header). */
inline std::uint64_t hash4(std::uint64_t key, std::uint64_t step, std::uint64_t counter, std::uint64_t stream)
{
  std::uint64_t state = UINT64_C(0x6a09e667f3bcc909);
  state               = splitmix64(state ^ splitmix64(key + UINT64_C(0x243f6a8885a308d3)));
  state               = splitmix64(state ^ splitmix64(step + UINT64_C(0x13198a2e03707344)));
  state               = splitmix64(state ^ splitmix64(counter + UINT64_C(0xa4093822299f31d0)));
  state               = splitmix64(state ^ splitmix64(stream + UINT64_C(0x082efa98ec4e6c89)));
  return splitmix64(state);
}

/*! Stream offset for a seed: 0 for seed 0, so seed 0 reproduces unseeded streams. */
inline std::uint64_t seed_mix(long long seed) { return seed == 0 ? 0 : splitmix64((std::uint64_t)seed ^ UINT64_C(0x5eed5eed5eed5eed)); }

/*! Uniform in [0, 1) from the upper 53 bits. */
inline double to_u01(std::uint64_t bits) { return (double)(bits >> 11) * (1.0 / 9007199254740992.0); }

inline double u01(std::uint64_t key, std::uint64_t step, std::uint64_t counter, std::uint64_t stream, long long seed)
{
  return to_u01(hash4(key, step, counter, stream ^ seed_mix(seed)));
}

/* Stream constants (ASCII tags) for the decisions that use this header. */
constexpr std::uint64_t STREAM_SF_DECIDE   = UINT64_C(0x53465f4445434944); /* "SF_DECID" */
constexpr std::uint64_t STREAM_SF_MAKESTAR = UINT64_C(0x53465f4d414b4553); /* "SF_MAKES" */
constexpr std::uint64_t STREAM_DUST_KEY    = UINT64_C(0x445553545f4b4559); /* "DUST_KEY" */
constexpr std::uint64_t STREAM_DUST_DIR    = UINT64_C(0x445553545f444952); /* "DUST_DIR" */
constexpr std::uint64_t STREAM_DUST_OFFSET = UINT64_C(0x445553545f4f4646); /* "DUST_OFF" */
constexpr std::uint64_t STREAM_DUST_SIZE   = UINT64_C(0x445553545f53495a); /* "DUST_SIZ" */
constexpr std::uint64_t STREAM_DUST_JITTER = UINT64_C(0x445553545f4a4954); /* "DUST_JIT" */
constexpr std::uint64_t STREAM_SHATTER     = UINT64_C(0x5348415454455220); /* "SHATTER " */
constexpr std::uint64_t STREAM_FRAGMENT    = UINT64_C(0x4652414731454e54); /* "FRAG1ENT" */
constexpr std::uint64_t STREAM_SNAP_KEY    = UINT64_C(0x534e41505f4b4559); /* "SNAP_KEY" */
}  // namespace cg_random

#endif
