/*******************************************************************************
 * \copyright   This file is part of the GADGET4 N-body/SPH code developed
 * \copyright   by Volker Springel. Copyright (C) 2014-2020 by Volker Springel
 * \copyright   (vspringel@mpa-garching.mpg.de) and all contributing authors.
 *******************************************************************************/

/*! \file restart.cc
 *
 * \brief handles the reading/writing of restart files
 */

// clang-format off
#include "gadgetconfig.h"
// clang-format on

#include "../io/restart.h"

#include <gsl/gsl_rng.h>
#include <stddef.h>
#include <vector>
#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef DUST
#include "../dust/dust.h"
#endif

#include "../data/allvars.h"
#include "../data/dtypes.h"
#include "../data/mymalloc.h"
#include "../domain/domain.h"
#include "../io/io.h"
#include "../lightcone/lightcone.h"
#include "../logs/logs.h"
#include "../logs/timer.h"
#include "../main/simulation.h"
#include "../mpi_utils/mpi_utils.h"
#include "../ngbtree/ngbtree.h"
#include "../system/system.h"
#include "../time_integration/timestep.h"

void restart::write(sim *Sim_ptr)
{
  Sim = Sim_ptr;
  do_restart(MODUS_WRITE);
}

/*! \brief This function loads the last restart file.
 *
 * Some parameters of the parameter file might be changed between restarting.
 * This function ensures that only the allowed parameters change,
 * otherwise the old value from the restart file is taken.
 * If the end time of the simulation changed readjust_timebase() is called in the end.
 */
void restart::load(sim *Sim_ptr)
{
  Sim                           = Sim_ptr;
  global_data_all_processes all = All; /* save global variables. (will be read from restart file) */

  do_restart(MODUS_READ); /* ... read restart file. Note: This also resets
                          all variables in the struct `All'.
                          However, during the run, some variables in the parameter
                          file are allowed to be changed, if desired. These need to
                          copied in the way below.
                        */

  /* now update those parameters that were changed in the parameterfile, and where a change is allowed */

  for(int i = 0; i < All.NParameters; i++)
    {
      if(All.ParametersChangeable[i] == PARAM_CHANGEABLE)
        {
          size_t off = (char *)All.ParametersValue[i] - (char *)&All;

          if(off > sizeof(All))
            Terminate("Invalid parameter pointer: '%s'  i=%d off=%lld\n", All.ParametersTag[i], i, (long long)off);

          switch(All.ParametersType[i])
            {
              case PARAM_DOUBLE:
                {
                  double *old_dbl = (double *)((char *)&All + off);
                  double *new_dbl = (double *)((char *)&all + off);

                  if(*new_dbl != *old_dbl)
                    {
                      mpi_printf("RESTART: %s modified from %g to %g while restarting at Time=%g\n", All.ParametersTag[i], *old_dbl,
                                 *new_dbl, All.Time);
                      *old_dbl = *new_dbl;
                    }
                }
                break;
              case PARAM_STRING:
                {
                  char *old_p = (char *)&All + off;
                  char *new_p = (char *)&all + off;
                  if(strncmp(new_p, old_p, MAXLEN_PARAM_VALUE))
                    {
                      mpi_printf("RESTART: %s modified from '%s' to '%s' while restarting at Time=%g\n", All.ParametersTag[i], old_p,
                                 new_p, All.Time);
                      strncpy(old_p, new_p, MAXLEN_PARAM_VALUE);
                    }
                }
                break;
              case PARAM_INT:
                {
                  int *old_int = (int *)((char *)&All + off);
                  int *new_int = (int *)((char *)&all + off);

                  if(*new_int != *old_int)
                    {
                      mpi_printf("RESTART: %s modified from %d to %d while restarting at Time=%g\n", All.ParametersTag[i], *old_int,
                                 *new_int, All.Time);
                      *old_int = *new_int;
                    }
                }
                break;
            }
        }
    }

  /* change in the output list table is always allowed */
  All.OutputListLength = all.OutputListLength;
  memcpy(All.OutputListTimes, all.OutputListTimes, sizeof(double) * All.OutputListLength);
  memcpy(All.OutputListFlag, all.OutputListFlag, sizeof(char) * All.OutputListLength);

  /* if the final time is changed, we process this with a special function */
  if(All.TimeMax != all.TimeMax)
    readjust_timebase(All.TimeMax, all.TimeMax);
}

void restart::backup_restartfiles(int task)
{
  char buf[MAXLEN_PATH_EXTRA];
  char buf_bak[MAXLEN_PATH_EXTRA];
  FILE *fcheck         = NULL;
  int bak_files_status = 0;

  mpi_printf("RESTART: Backing up restart files...\n");

  snprintf(buf, MAXLEN_PATH_EXTRA, "%s/restartfiles/%s.%d", All.OutputDir, "restart", task);
  snprintf(buf_bak, MAXLEN_PATH_EXTRA, "%s/restartfiles/bak-%s.%d", All.OutputDir, "restart", task);

  if((fcheck = fopen(buf, "r")))
    {
      fclose(fcheck);

      rename(buf, buf_bak);

      bak_files_status = 1;
    }

  int bak_files_status_sum;
  MPI_Allreduce(&bak_files_status, &bak_files_status_sum, 1, MPI_INT, MPI_SUM, Communicator);

  if(bak_files_status_sum != NTask && bak_files_status_sum != 0)
    mpi_printf("RESTART: some (%d) restart files were renamed to bak, but some (%d) weren't - something is very possibly wrong!",
               bak_files_status, NTask - bak_files_status);
  else if(bak_files_status_sum == NTask)
    mpi_printf("RESTART: done renaming pre-existing restart files to bak files.\n");
  else if(bak_files_status_sum == 0)
    mpi_printf("RESTART: no pre-existing restart files for renaming were found.\n");
}

/*! \brief This function reads or writes the restart files.
 *
 * Each processor writes its own restart file, with the
 * I/O being done in parallel. To avoid congestion of the disks
 * you can tell the program to restrict the number of files
 * that are simultaneously written to MaxFilesWithConcurrentIO.
 *
 * \param modus if modus>0  the restart()-routine reads,
 * if modus==0 it writes a restart file.
 */
void restart::do_restart(int modus)
{
#ifdef DO_NOT_PRODUCE_BIG_OUTPUT
  if(modus == MODUS_WRITE)
    {
      mpi_printf("RESTART: Omitting writing restart files.\n");
      return;
    }
#endif

  TIMER_START(CPU_RESTART);

  double t0 = Logs.second();
  reset_io_byte_count();

  if(modus == MODUS_READ)
    mpi_printf("RESTART: Loading restart files...\n");
  else if(modus == MODUS_WRITE)
    mpi_printf("RESTART: Writing restart files.\n");

  /* create directory for restartfiles */
  if(ThisTask == 0 && modus == MODUS_WRITE)
    {
      char buf[MAXLEN_PATH_EXTRA];
      snprintf(buf, MAXLEN_PATH_EXTRA, "%s/restartfiles", All.OutputDir);
      mkdir(buf, 02755);
    }
  MPI_Barrier(Communicator);

  if(All.MaxFilesWithConcurrentIO > NTask)
    {
      mpi_printf("NOTICE: MaxFilesWithConcurrentIO has been reduced to the number of processors\n");
      All.MaxFilesWithConcurrentIO = NTask;
    }

  if(All.MaxFilesWithConcurrentIO < 1)
    {
      mpi_printf("NOTICE: MaxFilesWithConcurrentIO has been set to be equal to the number of processors\n");
      All.MaxFilesWithConcurrentIO = NTask;
    }

  files_concurrent = All.MaxFilesWithConcurrentIO;

  files_groups = NTask / All.MaxFilesWithConcurrentIO;

  if(NTask % All.MaxFilesWithConcurrentIO)
    files_groups++;

  if(modus == MODUS_WRITE)
    backup_restartfiles(ThisTask);

  /* now work the I/O of the files, controlled by scheduler to achieve optimum I/O bandwidth under the constraint of a maximum number
   * for the concurrent file access */
  work_files(modus);

  /* check whether the restarts are all at the same time */
  if(modus == MODUS_READ) /* read */
    {
      global_data_all_processes all_task0;

      if(ThisTask == 0)
        all_task0 = All;

      MPI_Bcast(&all_task0, sizeof(global_data_all_processes), MPI_BYTE, 0, Communicator);

      if(all_task0.Time != All.Time)
        Terminate("The restart file on task=%d is not consistent with the one on task=0\n", ThisTask);
    }

  long long byte_count = get_io_byte_count(), byte_count_all;
  sumup_longs(1, &byte_count, &byte_count_all, Communicator);

  double t1 = Logs.second();

  mpi_printf("RESTART: done. load/save took %g sec, total size %g MB, corresponds to effective I/O rate of %g MB/sec\n",
             Logs.timediff(t0, t1), byte_count_all / (1024.0 * 1024.0), byte_count_all / (1024.0 * 1024.0) / Logs.timediff(t0, t1));

  TIMER_STOP(CPU_RESTART);
}

void restart::polling(int modus)
{
  if(ThisTask == 0)
    if(files_completed < NTask)
      {
        MPI_Status status;
        int flag;

        /* now check for a completion message  */
        MPI_Iprobe(MPI_ANY_SOURCE, TAG_KEY, Communicator, &flag, &status);

        if(flag)
          {
            int source = status.MPI_SOURCE;

            int dummy;
            MPI_Recv(&dummy, 1, MPI_INT, source, TAG_KEY, Communicator, MPI_STATUS_IGNORE);
            files_completed++;

            if(files_started < NTask)
              {
                if((files_started % files_concurrent) == 0)
                  {
                    if(modus == MODUS_READ)
                      mpi_printf("RESTART: Loading restart files group #%d out of %d...\n", (files_started / files_concurrent) + 1,
                                 files_groups);
                    else if(modus == MODUS_WRITE)
                      mpi_printf("RESTART: Writing restart files group #%d out of %d...\n", (files_started / files_concurrent) + 1,
                                 files_groups);
                  }

                /* send start signal */
                MPI_Ssend(&ThisTask, 1, MPI_INT, seq[files_started++].thistask, TAG_N, Communicator);
              }
          }
      }
}

void restart::work_files(int modus)
{
  if(ThisTask == 0)
    if(!(seq = (seq_data *)malloc(NTask * sizeof(seq_data))))
      Terminate("can't allocate seq_data");

  seq_data seq_loc;
  seq_loc.thistask   = ThisTask;
  seq_loc.rankinnode = RankInThisNode;
  seq_loc.thisnode   = ThisNode;

  MPI_Gather(&seq_loc, sizeof(seq_data), MPI_BYTE, seq, sizeof(seq_data), MPI_BYTE, 0, Communicator);

  if(modus == MODUS_READ)
    MPI_Comm_split(Communicator, Shmem.Island_Smallest_WorldTask, 0, &Sim->NgbTree.TreeSharedMemComm);

  if(ThisTask == 0)
    {
      std::sort(seq, seq + NTask);

      files_started   = 0;
      files_completed = 0;

      if((files_started % files_concurrent) == 0)
        {
          if(modus == MODUS_READ)
            mpi_printf("RESTART: Loading restart files group #%d out of %d...\n", (files_started / files_concurrent) + 1,
                       files_groups);
          else if(modus == MODUS_WRITE)
            mpi_printf("RESTART: Writing restart files group #%d out of %d...\n", (files_started / files_concurrent) + 1,
                       files_groups);
        }

      for(int i = 1; i < All.MaxFilesWithConcurrentIO; i++)
        {
          files_started++;
          MPI_Ssend(&ThisTask, 1, MPI_INT, seq[i].thistask, TAG_N, Communicator);
        }

      files_started++;
      contents_restart_file(modus);
      files_completed++;

      if(files_started < NTask)
        {
          if((files_started % files_concurrent) == 0)
            {
              if(modus == MODUS_READ)
                mpi_printf("RESTART: Loading restart files group #%d out of %d...\n", (files_started / files_concurrent) + 1,
                           files_groups);
              else if(modus == MODUS_WRITE)
                mpi_printf("RESTART: Writing restart files group #%d out of %d...\n", (files_started / files_concurrent) + 1,
                           files_groups);
            }

          /* send start signal */
          MPI_Ssend(&ThisTask, 1, MPI_INT, seq[files_started++].thistask, TAG_N, Communicator);
        }

      while(files_completed < NTask)
        polling(modus);

      free(seq);
    }
  else
    {
      /* wait for start signal */
      int dummy;
      MPI_Recv(&dummy, 1, MPI_INT, 0, TAG_N, Communicator, MPI_STATUS_IGNORE); /* wait until we are told to start */

      contents_restart_file(modus);

      /* send back completion notice */
      MPI_Ssend(&ThisTask, 1, MPI_INT, 0, TAG_KEY, Communicator);
    }

  if(modus == MODUS_READ)
    Sim->NgbTree.treeallocate_share_topnode_addresses();
}

void restart::contents_restart_file(int modus)
{
  char buf[MAXLEN_PATH_EXTRA];
  snprintf(buf, MAXLEN_PATH_EXTRA, "%s/restartfiles/%s.%d", All.OutputDir, "restart", ThisTask);

  if(modus == MODUS_READ)
    {
      if(!(fd = fopen(buf, "r")))
        {
          Terminate("RESTART: Restart file '%s' not found.\n", buf);
        }
    }
  else if(modus == MODUS_WRITE)
    {
      if(!(fd = fopen(buf, "w")))
        {
          Terminate("RESTART: Restart file '%s' cannot be opened.\n", buf);
        }
    }
  else
    Terminate("unknown modus\n");

#ifdef FEEDBACK
  // Versioned prefix is deliberately incompatible with pre-pilot restarts.
  // Check BEFORE interpreting either All or particle_data with the new layout.
  unsigned long long agb_magic = 0x4347414742303034ULL;
  int agb_mode = All.AGBFeedbackMode;
  unsigned long long agb_layout[3] = {
      (unsigned long long)All.get_data_size(),
      (unsigned long long)sizeof(particle_data),
      (unsigned long long)sizeof(sph_particle_data)};
  const int expected_mode = agb_mode;
  const unsigned long long expected_layout[3] = {
      agb_layout[0], agb_layout[1], agb_layout[2]};
  byten(&agb_magic, sizeof(agb_magic), modus);
  byten(&agb_mode, sizeof(agb_mode), modus);
  byten(agb_layout, sizeof(agb_layout), modus);
  if(agb_magic != 0x4347414742303034ULL || agb_mode != expected_mode)
    Terminate("Incompatible AGB restart: use this pilot's own restart files and unchanged mode");
  for(int k = 0; k < 3; ++k)
    if(agb_layout[k] != expected_layout[k])
      Terminate("Incompatible AGB restart memory layout");
#endif

  /* common data  */
  byten(All.get_data_ptr(), All.get_data_size(), modus);

  /* converter data to integer coordinates*/
  intposconvert *converter = &Sim->Sp;
  byten(converter, sizeof(intposconvert), modus);

  in(&Sim->Sp.MaxPart, modus);
  in(&Sim->Sp.MaxPartSph, modus);
  byten(&Sim->Sp.TotNumPart, sizeof(Sim->Sp.TotNumPart), modus);
  byten(&Sim->Sp.TotNumGas, sizeof(Sim->Sp.TotNumGas), modus);

  if(modus == MODUS_READ) /* read */
    Sim->Sp.allocate_memory();

  in(&Sim->Sp.NumPart, modus);

  /* Particle data  */
  byten(&Sim->Sp.P[0], Sim->Sp.NumPart * sizeof(particle_data), modus);

  in(&Sim->Sp.NumGas, modus);

  if(Sim->Sp.NumGas > 0)
    {
      /* Sph-Particle data  */
      byten(&Sim->Sp.SphP[0], Sim->Sp.NumGas * sizeof(sph_particle_data), modus);
    }

#ifdef DUST
  /* DustP[] is written in its original (pre-DTG-cache) layout: each record is
   * truncated at LocalDTG.  This keeps restart files from older executables
   * readable.  The cache fields follow in an appended block at the end of the
   * file; see "CosmicGrain DTG cache block" below. */
  if(Sim->Sp.NumPart > 0)
    {
      const size_t legacy_size = offsetof(dust_data, LocalDTG);
      std::vector<char> legacy((size_t)Sim->Sp.NumPart * legacy_size);

      if(modus == MODUS_WRITE)
        for(int i = 0; i < Sim->Sp.NumPart; i++)
          memcpy(&legacy[(size_t)i * legacy_size], &Sim->Sp.DustP[i], legacy_size);

      byten(legacy.data(), legacy.size(), modus);

      if(modus == MODUS_READ)
        for(int i = 0; i < Sim->Sp.NumPart; i++)
          {
            memset(&Sim->Sp.DustP[i], 0, sizeof(dust_data));
            memcpy(&Sim->Sp.DustP[i], &legacy[(size_t)i * legacy_size], legacy_size);
          }
    }
#endif

#if defined(MERGERTREE) && defined(SUBFIND)
  byten(&Sim->MergerTree.PrevTotNsubhalos, sizeof(long long), modus);
  byten(&Sim->MergerTree.PrevNsubhalos, sizeof(int), modus);
#endif

  /* lightcone particle data  */
#ifdef LIGHTCONE_PARTICLES
  /* converter data to integer coordinates*/
  intposconvert *converter_lp = &Sim->Lp;
  byten(converter_lp, sizeof(intposconvert), modus);

  in(&Sim->Lp.MaxPart, modus);
  byten(&Sim->Lp.TotNumPart, sizeof(Sim->Lp.TotNumPart), modus);

  if(modus == MODUS_READ) /* read */
    Sim->Lp.allocate_memory();

  in(&Sim->Lp.NumPart, modus);
  byten(&Sim->Lp.P[0], Sim->Lp.NumPart * sizeof(lightcone_particle_data), modus);
#endif

  /* lightcone massmap data  */
#ifdef LIGHTCONE_MASSMAPS
  in(&Sim->Mp.MaxPart, modus);

  if(modus == MODUS_READ)
    Sim->Mp.allocate_memory();

  in(&Sim->Mp.NumPart, modus);
  byten(&Sim->Mp.P[0], Sim->Mp.NumPart * sizeof(lightcone_massmap_data), modus);

  /* allocate and clear local piece of mass map if needed */
  if(modus == MODUS_READ)
    {
      Sim->LightCone.Mp->Npix = nside2npix(All.LightConeMassMapsNside);
      subdivide_evenly(Sim->LightCone.Mp->Npix, NTask, ThisTask, &Sim->LightCone.Mp->FirstPix, &Sim->LightCone.Mp->NpixLoc);

      Sim->LightCone.MassMap =
          (double *)Mem.mymalloc_movable_clear(&Sim->LightCone.MassMap, "MassMap", Sim->LightCone.Mp->NpixLoc * sizeof(double));
    }

  byten(Sim->LightCone.MassMap, Sim->LightCone.Mp->NpixLoc * sizeof(double), modus);
#endif

  /* write state of random number generator */
  byten(gsl_rng_state(random_generator), gsl_rng_size(random_generator), modus);

  byten(Logs.CPU_Step, logs::CPU_LAST * sizeof(double), modus);
  byten(Logs.CPU_Step_Stored, logs::CPU_LAST * sizeof(double), modus);
  byten(Logs.CPU_Sum, logs::CPU_LAST * sizeof(double), modus);

  /* now store variables for time integration bookkeeping */
  byten(Sim->Sp.TimeBinSynchronized, TIMEBINS * sizeof(int), modus);

  in(&Sim->Sp.TimeBinsHydro.NActiveParticles, modus);
  in(&Sim->Sp.TimeBinsGravity.NActiveParticles, modus);
  byten(&Sim->Sp.TimeBinsHydro.GlobalNActiveParticles, sizeof(long long), modus);
  byten(&Sim->Sp.TimeBinsGravity.GlobalNActiveParticles, sizeof(long long), modus);
  byten(Sim->Sp.TimeBinsHydro.ActiveParticleList, Sim->Sp.TimeBinsHydro.NActiveParticles * sizeof(int), modus);
  byten(Sim->Sp.TimeBinsGravity.ActiveParticleList, Sim->Sp.TimeBinsGravity.NActiveParticles * sizeof(int), modus);
  byten(Sim->Sp.TimeBinsHydro.NextInTimeBin, Sim->Sp.NumGas * sizeof(int), modus);
  byten(Sim->Sp.TimeBinsGravity.NextInTimeBin, Sim->Sp.NumPart * sizeof(int), modus);
  byten(Sim->Sp.TimeBinsHydro.PrevInTimeBin, Sim->Sp.NumGas * sizeof(int), modus);
  byten(Sim->Sp.TimeBinsGravity.PrevInTimeBin, Sim->Sp.NumPart * sizeof(int), modus);
  byten(Sim->Sp.TimeBinsHydro.TimeBinCount, TIMEBINS * sizeof(int), modus);
  byten(Sim->Sp.TimeBinsGravity.TimeBinCount, TIMEBINS * sizeof(int), modus);
  byten(Sim->Sp.TimeBinsHydro.FirstInTimeBin, TIMEBINS * sizeof(int), modus);
  byten(Sim->Sp.TimeBinsGravity.FirstInTimeBin, TIMEBINS * sizeof(int), modus);
  byten(Sim->Sp.TimeBinsHydro.LastInTimeBin, TIMEBINS * sizeof(int), modus);
  byten(Sim->Sp.TimeBinsGravity.LastInTimeBin, TIMEBINS * sizeof(int), modus);

#ifdef STARFORMATION
  byten(Sim->Sp.TimeBinSfr, TIMEBINS * sizeof(double), modus);
#endif

  /* now store relevant data for tree */

  in(&Sim->Domain.NTopleaves, modus);
  in(&Sim->Domain.NTopnodes, modus);

  in(&Sim->NgbTree.MaxPart, modus);
  in(&Sim->NgbTree.MaxNodes, modus);
  in(&Sim->NgbTree.NumNodes, modus);
  in(&Sim->NgbTree.NumPartImported, modus);
  in(&Sim->NgbTree.FirstNonTopLevelNode, modus);
  in(&Sim->NgbTree.ImportedNodeOffset, modus);
  in(&Sim->NgbTree.EndOfTreePoints, modus);
  in(&Sim->NgbTree.EndOfForeignNodes, modus);

  if(modus == MODUS_READ)
    {
      Sim->Domain.domain_allocate(Sim->Domain.NTopnodes);

      /* passing a negative number to the allocate call will here prevent that NgbTree.MaxPart and NgbTree.MaxNodes are recomputed */
      Sim->NgbTree.treeallocate(-1, &Sim->Sp, &Sim->Domain);

      if(Sim->NgbTree.MaxPart != 0)
        {
          Sim->NgbTree.Points   = (ngbpoint_data *)Mem.mymalloc_movable(&Sim->NgbTree.Points, "Points",
                                                                        Sim->NgbTree.NumPartImported * sizeof(ngbpoint_data));
          Sim->NgbTree.Nextnode = (int *)Mem.mymalloc_movable(
              &Sim->NgbTree.Nextnode, "Nextnode",
              (Sim->NgbTree.MaxPart + Sim->Domain.NTopleaves + Sim->NgbTree.NumPartImported) * sizeof(int));
          Sim->NgbTree.Father = (int *)Mem.mymalloc_movable(&Sim->NgbTree.Father, "Father",
                                                            (Sim->NgbTree.MaxPart + Sim->NgbTree.NumPartImported) * sizeof(int));
        }
    }

  if(Sim->Sp.TotNumGas > 0)
    {
      byten(Sim->NgbTree.Nodes + Sim->NgbTree.MaxPart + Sim->Domain.NTopnodes,
            (Sim->NgbTree.NumNodes - Sim->Domain.NTopnodes) * sizeof(ngbnode), modus);
      byten(Sim->NgbTree.Nextnode, (Sim->NgbTree.MaxPart + Sim->Domain.NTopleaves) * sizeof(int), modus);
      byten(Sim->NgbTree.Father, Sim->NgbTree.MaxPart * sizeof(int), modus);

      if(Sim->NgbTree.TreeSharedMem_ThisTask == 0)
        {
          byten(Sim->NgbTree.TopNodes + Sim->NgbTree.MaxPart, Sim->Domain.NTopnodes * sizeof(ngbnode), modus);
          byten(Sim->NgbTree.NodeIndex, Sim->Domain.NTopleaves * sizeof(int), modus);
          byten(Sim->NgbTree.NodeSibling, Sim->Domain.NTopleaves * sizeof(int), modus);
          byten(Sim->NgbTree.NodeLevel, Sim->Domain.NTopleaves * sizeof(unsigned char), modus);
        }
    }

  byten(Sim->Domain.TopNodes, Sim->Domain.NTopnodes * Sim->Domain.domain_sizeof_topnode_data(), modus);
  byten(Sim->Domain.TaskOfLeaf, Sim->Domain.NTopleaves * sizeof(int), modus);
  byten(Sim->Domain.ListOfTopleaves, Sim->Domain.NTopleaves * sizeof(int), modus);
  byten(Sim->Domain.FirstTopleafOfTask, NTask * sizeof(int), modus);
  byten(Sim->Domain.NumTopleafOfTask, NTask * sizeof(int), modus);

#ifdef DUST
  /* Optional append-only CosmicGrain block.  It deliberately lives after the
   * original GADGET restart payload, which keeps restart files written by the
   * pre-cadence executable readable.  Fixed-width fields are written one at a
   * time to avoid compiler-dependent structure padding. */
  const uint64_t dust_restart_magic = UINT64_C(0x43475241494E4454); /* CGRAINDT */
  const uint32_t dust_restart_version = 2;

  if(modus == MODUS_WRITE)
    {
      int32_t accumulated_steps = Sim->DustAccumulatedSyncPoints;
      int64_t created = (int64_t)LocalDustCreatedThisStep;
      int64_t destroyed = (int64_t)LocalDustDestroyedThisStep;
      int32_t needs_sync = DustNeedsSynchronization;

      my_fwrite((void *)&dust_restart_magic, sizeof(dust_restart_magic), 1, fd);
      my_fwrite((void *)&dust_restart_version, sizeof(dust_restart_version), 1, fd);
      my_fwrite(&accumulated_steps, sizeof(accumulated_steps), 1, fd);
      my_fwrite(&Sim->DustAccumulatedPhysicalTime, sizeof(Sim->DustAccumulatedPhysicalTime), 1, fd);
      my_fwrite(&created, sizeof(created), 1, fd);
      my_fwrite(&destroyed, sizeof(destroyed), 1, fd);
      my_fwrite(&LocalDustMassChange, sizeof(LocalDustMassChange), 1, fd);
      my_fwrite(&needs_sync, sizeof(needs_sync), 1, fd);
    }
  else
    {
      uint64_t magic = 0;
      size_t got = fread(&magic, sizeof(magic), 1, fd);

      if(got == 0 && feof(fd))
        {
          /* Legacy restart: no interval was persisted by the old executable.
           * Begin a fresh cadence window without altering particle state. */
          clearerr(fd);
          Sim->DustAccumulatedSyncPoints = 0;
          Sim->DustAccumulatedPhysicalTime = 0.0;
          LocalDustCreatedThisStep = 0;
          LocalDustDestroyedThisStep = 0;
          LocalDustMassChange = 0.0;
          DustNeedsSynchronization = 0;
          if(All.ThisTask == 0)
            printf("RESTART: legacy file has no CosmicGrain dust-cadence state; starting a new cadence window.\n");
        }
      else
        {
          uint32_t version = 0;
          int32_t accumulated_steps = 0, needs_sync = 0;
          int64_t created = 0, destroyed = 0;

          if(got != 1 || magic != dust_restart_magic)
            Terminate("RESTART: invalid CosmicGrain dust-cadence block (magic=%llu)",
                      (unsigned long long)magic);

          my_fread(&version, sizeof(version), 1, fd);
          if(version != 1 && version != dust_restart_version)
            Terminate("RESTART: unsupported CosmicGrain dust-cadence version=%u", version);

          /* Version 1 briefly stored a duplicate cadence value.  Consume and
           * ignore it: the active value always comes from the parameter file. */
          if(version == 1)
            {
              int32_t obsolete_cadence = 0;
              my_fread(&obsolete_cadence, sizeof(obsolete_cadence), 1, fd);
            }

          my_fread(&accumulated_steps, sizeof(accumulated_steps), 1, fd);
          my_fread(&Sim->DustAccumulatedPhysicalTime, sizeof(Sim->DustAccumulatedPhysicalTime), 1, fd);
          my_fread(&created, sizeof(created), 1, fd);
          my_fread(&destroyed, sizeof(destroyed), 1, fd);
          my_fread(&LocalDustMassChange, sizeof(LocalDustMassChange), 1, fd);
          my_fread(&needs_sync, sizeof(needs_sync), 1, fd);

          if(accumulated_steps < 0 || !isfinite(Sim->DustAccumulatedPhysicalTime) ||
             Sim->DustAccumulatedPhysicalTime < 0.0)
            Terminate("RESTART: invalid dust-cadence state steps=%d dt=%g",
                      accumulated_steps, Sim->DustAccumulatedPhysicalTime);

          Sim->DustAccumulatedSyncPoints = accumulated_steps;
          LocalDustCreatedThisStep = (long long)created;
          LocalDustDestroyedThisStep = (long long)destroyed;
          DustNeedsSynchronization = needs_sync;
        }
    }
#endif

#ifdef DUST
  /* CosmicGrain DTG cache block.  Appended last and detected by EOF, so files
   * without it (all restarts written before the cache existed) still load;
   * their cache simply starts empty and is rebuilt on the first dust call. */
  {
    const uint64_t dtg_cache_magic = UINT64_C(0x4347445447434831); /* CGDTGCH1 */
    const int n = Sim->Sp.NumPart;

    if(modus == MODUS_WRITE)
      {
        int32_t count = n;
        my_fwrite((void *)&dtg_cache_magic, sizeof(dtg_cache_magic), 1, fd);
        my_fwrite(&count, sizeof(count), 1, fd);
        std::vector<float> dtg((size_t)n);
        std::vector<int32_t> age((size_t)n);
        for(int i = 0; i < n; i++)
          {
            dtg[i] = Sim->Sp.DustP[i].LocalDTG;
            age[i] = Sim->Sp.DustP[i].DTGAge;
          }
        if(n > 0)
          {
            byten(dtg.data(), dtg.size() * sizeof(float), modus);
            byten(age.data(), age.size() * sizeof(int32_t), modus);
          }
      }
    else
      {
        uint64_t magic = 0;
        size_t got = fread(&magic, sizeof(magic), 1, fd);

        if(got == 0 && feof(fd))
          {
            clearerr(fd);
            if(All.ThisTask == 0)
              printf("RESTART: no CosmicGrain DTG cache block; cache starts empty.\n");
          }
        else
          {
            int32_t count = -1;
            if(got != 1 || magic != dtg_cache_magic)
              Terminate("RESTART: invalid CosmicGrain DTG cache block (magic=%llu)",
                        (unsigned long long)magic);
            my_fread(&count, sizeof(count), 1, fd);
            if(count != n)
              Terminate("RESTART: DTG cache block count=%d does not match NumPart=%d", count, n);
            std::vector<float> dtg((size_t)n);
            std::vector<int32_t> age((size_t)n);
            if(n > 0)
              {
                byten(dtg.data(), dtg.size() * sizeof(float), modus);
                byten(age.data(), age.size() * sizeof(int32_t), modus);
              }
            for(int i = 0; i < n; i++)
              {
                Sim->Sp.DustP[i].LocalDTG = dtg[i];
                Sim->Sp.DustP[i].DTGAge = age[i];
              }
          }
      }
  }

  /* CosmicGrain dust RNG keys (system/cg_random.h).  Appended after the DTG
   * cache block and detected by EOF in the same way: restart files without it
   * load with RngKey = 0, and dust_rng_key() then derives keys from the IDs. */
  {
    const uint64_t rng_key_magic = UINT64_C(0x4347524e474b5931); /* CGRNGKY1 */
    const int n = Sim->Sp.NumPart;

    if(modus == MODUS_WRITE)
      {
        int32_t count = n;
        my_fwrite((void *)&rng_key_magic, sizeof(rng_key_magic), 1, fd);
        my_fwrite(&count, sizeof(count), 1, fd);
        std::vector<uint64_t> key((size_t)n);
        for(int i = 0; i < n; i++)
          key[i] = Sim->Sp.DustP[i].RngKey;
        if(n > 0)
          byten(key.data(), key.size() * sizeof(uint64_t), modus);
      }
    else
      {
        for(int i = 0; i < n; i++)
          Sim->Sp.DustP[i].RngKey = 0;
        uint64_t magic = 0;
        size_t got = fread(&magic, sizeof(magic), 1, fd);

        if(got == 0 && feof(fd))
          {
            clearerr(fd);
            if(All.ThisTask == 0)
              printf("RESTART: no CosmicGrain RNG key block; dust keys derived from IDs.\n");
          }
        else
          {
            int32_t count = -1;
            if(got != 1 || magic != rng_key_magic)
              Terminate("RESTART: invalid CosmicGrain RNG key block (magic=%llu)", (unsigned long long)magic);
            my_fread(&count, sizeof(count), 1, fd);
            if(count != n)
              Terminate("RESTART: RNG key block count=%d does not match NumPart=%d", count, n);
            std::vector<uint64_t> key((size_t)n);
            if(n > 0)
              byten(key.data(), key.size() * sizeof(uint64_t), modus);
            for(int i = 0; i < n; i++)
              Sim->Sp.DustP[i].RngKey = key[i];
          }
      }
  }
#endif

  fclose(fd);
}

/*! \brief Adjusts the timeline if the TimeMax variable is
 * increased between a restart.
 *
 * The approach taken here is to reduce the resolution of the
 * integer timeline by factors of 2 until the new final time
 * can be reached within TIMEBASE.
 *
 * \param TimeMax_old old final time
 * \param TimeMax_new new final time (must be larger than old one)
 */
void restart::readjust_timebase(double TimeMax_old, double TimeMax_new)
{
  mpi_printf("\nRESTART: All.TimeMax has been changed in the parameterfile from %g to %g. Need to adjust integer timeline.\n",
             TimeMax_old, TimeMax_new);

  if(TimeMax_new < TimeMax_old)
    Terminate("\nIt is not allowed to reduce All.TimeMax\n");

  long long ti_end;

  if(All.ComovingIntegrationOn)
    ti_end = (long long)(log(TimeMax_new / All.TimeBegin) / All.Timebase_interval);
  else
    ti_end = (long long)((TimeMax_new - All.TimeBegin) / All.Timebase_interval);

  while(ti_end > TIMEBASE)
    {
      All.Timebase_interval *= 2.0;

      ti_end /= 2;
      All.Ti_Current /= 2;

#if defined(PMGRID) && !defined(TREEPM_NOTIMESPLIT)
      All.PM_Ti_begstep /= 2;
      All.PM_Ti_endstep /= 2;
#endif

#ifdef FORCE_EQUAL_TIMESTEPS
      All.GlobalTimeStep /= 2;
#endif

      for(int n = 0; n < TIMEBINS; n++)
        All.Ti_begstep[n] /= 2;

      All.Ti_nextoutput /= 2;
      All.Ti_lastoutput /= 2;

      for(int i = 0; i < Sim->Sp.NumPart; i++)
        {
          Sim->Sp.P[i].Ti_Current = Sim->Sp.P[i].Ti_Current / 2;

          if(Sim->Sp.P[i].TimeBinGrav > 0)
            {
              int oldbin = Sim->Sp.P[i].TimeBinGrav;
              int newbin = oldbin - 1;

              if(newbin <= 0)
                Terminate("Error in readjust_timebase(). Minimum Timebin for particle %d reached.\n", i);

              Sim->Sp.TimeBinsGravity.timebin_move_particle(i, oldbin, newbin);
              Sim->Sp.P[i].TimeBinGrav = newbin;
            }

          if(Sim->Sp.P[i].getType() == 0)
            {
              if(Sim->Sp.P[i].getTimeBinHydro() > 0)
                {
                  int oldbin = Sim->Sp.P[i].getTimeBinHydro();
                  int newbin = oldbin - 1;

                  if(newbin <= 0)
                    Terminate("Error in readjust_timebase(). Minimum Timebin (hydro) for sph particle %d reached.\n", i);

                  Sim->Sp.TimeBinsHydro.timebin_move_particle(i, oldbin, newbin);
                  Sim->Sp.P[i].setTimeBinHydro(newbin);
                }
            }
        }
    }

  All.TimeMax = TimeMax_new;
}

void restart::byten(void *x, size_t n, int modus)
{
  char *p = (char *)x;

  while(n > BLKSIZE)
    {
      byten_doit(p, BLKSIZE, modus);
      p += BLKSIZE;
      n -= BLKSIZE;
      polling(modus);
    }

  if(n > 0)
    byten_doit(p, n, modus);
}

/*! \brief reads/writes n bytes to a restart file
 */
void restart::byten_doit(void *x, size_t n, int modus)
{
  if(modus == MODUS_READ)
    my_fread(x, n, 1, fd);
  else
    my_fwrite(x, n, 1, fd);
}

/*! \brief reads/writes one integer to a restart file
 *
 * \param x pointer to the integer
 * \param modus if modus>0  the restart()-routine reads,
 * if modus==0 it writes a restart file.
 */
void restart::in(int *x, int modus) { byten(x, sizeof(int), modus); }