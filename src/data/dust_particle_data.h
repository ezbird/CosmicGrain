/*******************************************************************************
 * \file dust_particle_data.h
 *
 * \brief defines the structure holding the extra data for dust particles
 *******************************************************************************/

#ifndef DUSTPARTDATA_H
#define DUSTPARTDATA_H

#include "gadgetconfig.h"

#include <cstdint>

#include "../data/dtypes.h"

#ifdef DUST

/** Holds data that is stored for each dust particle in addition to
    the collisionless variables in particle_data.
 */
struct dust_data
{
  float GrainRadius;        /*!< grain radius in nm (e.g., 100 = 0.1 micron) */
  float CarbonMassFraction; /*!< fraction of mass in carbonaceous grains (0-1) */
  float DustTemperature;    /*!< dust temperature in K */
  float BirthPos[3];        /*!< star birth position in comoving kpc/h */
  int DustSource;           /*!< dust source: 0=SNII, 1=AGB, 2=LRN */

  /* Fields below are NOT part of the legacy restart payload.  restart.cc
   * writes DustP[] truncated at LocalDTG (the original layout) and stores
   * these in an appended block, so pre-cache restart files remain readable.
   * New fields must be added after LocalDTG and to that appended block. */
  float LocalDTG; /*!< cached neighborhood dust-to-gas ratio; <= 0 means no valid cache */
  int DTGAge;     /*!< dust calls since LocalDTG was last recomputed */
  /* Where and with which sphere LocalDTG was last computed (cell columns,
   * DustLocalDTGMethod 1).  Not in restart files: zero after a restart, which
   * marks the cache invalid, so every grain is recomputed on the first call. */
  float DTGRefPos[3]; /*!< grain position at the last recompute, code length units */
  float DTGRefRadius; /*!< sphere radius at the last recompute; <= 0 means no reference */
  /* Key of this particle's random draws (system/cg_random.h): set at spawn from the parent star's ID and the
   * spawn event, or from the snapshot ID on a snapshot start, so it does not depend on the MPI layout (dust IDs
   * do: they come from per-rank ID blocks).  Stored in the restart files' CGRNGKY1 block; 0 means unset. */
  std::uint64_t RngKey;
};

#endif

#endif