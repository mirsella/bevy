use alloc::vec::Vec;
use core::{ops::Range, panic::AssertUnwindSafe};
use fixedbitset::FixedBitSet;

use alloc::string::ToString as _;
#[cfg(feature = "trace")]
use tracing::info_span;

#[cfg(feature = "std")]
use std::eprintln;

use crate::{
    error::{ErrorContext, ErrorHandler},
    schedule::{
        is_apply_deferred, BoxedCondition, ConditionWithAccess, SystemExecutor, SystemSchedule,
    },
    system::{RunSystemError, ScheduleSystem},
    world::World,
};

#[cfg(feature = "hotpatching")]
use crate::{change_detection::DetectChanges, HotPatchChanges};

use super::__rust_begin_short_backtrace;

/// Lab only: while this holds, every executor adds up how long each of its systems takes; once it no
/// longer holds, each prints its table on its next run.
pub static LAB_TIMES: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

#[derive(Default)]
struct LabTimes {
    on: bool,
    runs: u32,
    total: u64,
    rows: Vec<LabRow>,
    last: Option<std::time::Instant>,
}

#[derive(Default, Clone, Copy)]
struct LabRow {
    run: u64,
    ran: u32,
    skip: u64,
    skipped: u32,
    apply: u64,
}

impl LabTimes {
    /// The time since the last call, in nanoseconds.
    fn lap(&mut self) -> u64 {
        let now = std::time::Instant::now();
        let lap = self.last.replace(now).map_or(0, |last| (now - last).as_nanos() as u64);
        self.total += lap;
        lap
    }

    fn start(&mut self, schedule: &SystemSchedule) {
        let on = LAB_TIMES.load(core::sync::atomic::Ordering::Relaxed);
        if on != self.on {
            self.on = on;
            if on {
                *self = Self { on, rows: alloc::vec![LabRow::default(); schedule.systems.len()], ..Default::default() };
            } else {
                let first = schedule.systems.first().map(|system| system.system.name().to_string()).unwrap_or_default();
                log::info!("systime schedule|{:?}|{}|{}|{}|{first}", std::thread::current().name(), self.runs, self.total / 1000, self.rows.len());
                for (row, system) in self.rows.iter().zip(&schedule.systems) {
                    if row.run + row.skip + row.apply >= 1_000 * u64::from(self.runs) {
                        // The log drops lines that come faster.
                        std::thread::sleep(std::time::Duration::from_millis(3));
                        log::info!("systime {}|{}|{}|{}|{}|{}", system.system.name(), row.run / 1000, row.ran, row.skip / 1000, row.skipped, row.apply / 1000);
                    }
                }
            }
        }
        if on {
            if self.rows.len() != schedule.systems.len() {
                self.rows = alloc::vec![LabRow::default(); schedule.systems.len()];
            }
            self.runs += 1;
            self.last = Some(std::time::Instant::now());
        }
    }
}

/// Runs the schedule using a single thread.
///
/// Useful if you're dealing with a single-threaded environment, saving your threads for
/// other things, or just trying minimize overhead.
#[derive(Default)]
pub struct SingleThreadedExecutor {
    /// Systems that do not run this time: a condition of one of their sets failed, or stepping
    /// skips them.
    skipped_systems: FixedBitSet,
    /// Systems that have run but have not had their buffers applied.
    unapplied_systems: FixedBitSet,
    /// Setting when true applies deferred system buffers after all systems have run
    apply_final_deferred: bool,
    /// Per-system facts gathered in `init`. The run loop visits every system each time, so it
    /// reads these dense tables instead of each system's cold memory.
    plan: Plan,
    lab: LabTimes,
}

#[derive(Default)]
struct Plan {
    systems: Vec<PlannedSystem>,
    /// Every conditional set, in the order the run loop comes to them. Systems are always visited in
    /// schedule order, so a set's conditions are evaluated at its first system.
    sets: Vec<usize>,
}

#[derive(Clone, Copy)]
struct PlannedSystem {
    /// How many entries of [`Plan::sets`] start with this system.
    first_of_sets: u32,
    has_conditions: bool,
    /// It is an [`ApplyDeferred`](super::ApplyDeferred) sync point.
    is_sync_point: bool,
    /// It has deferred buffers. The others have nothing to apply.
    has_deferred: bool,
}

impl Plan {
    fn new(schedule: &SystemSchedule) -> Self {
        let mut sets = Vec::with_capacity(schedule.set_ids.len());
        let mut seen_sets = FixedBitSet::with_capacity(schedule.set_ids.len());
        let systems = schedule
            .systems
            .iter()
            .enumerate()
            .map(|(index, system)| {
                let first_set = sets.len();
                let sets_of_system = &schedule.sets_with_conditions_of_systems[index];
                sets.extend(sets_of_system.difference(&seen_sets));
                seen_sets.union_with(sets_of_system);
                PlannedSystem {
                    first_of_sets: (sets.len() - first_set) as u32,
                    has_conditions: !schedule.system_conditions[index].is_empty(),
                    is_sync_point: is_apply_deferred(&*system.system),
                    has_deferred: system.system.has_deferred(),
                }
            })
            .collect();
        Self { systems, sets }
    }
}

impl SystemExecutor for SingleThreadedExecutor {
    fn init(&mut self, schedule: &SystemSchedule) {
        // pre-allocate space
        let sys_count = schedule.system_ids.len();
        self.skipped_systems = FixedBitSet::with_capacity(sys_count);
        self.unapplied_systems = FixedBitSet::with_capacity(sys_count);
        self.plan = Plan::new(schedule);

        let of_systems = schedule.system_conditions.iter().flatten();
        let of_sets = schedule.set_conditions.iter().flatten();
        for ConditionWithAccess { condition, .. } in of_systems.chain(of_sets) {
            if condition.has_deferred() {
                log::error!(
                    "Run condition `{}` queues commands, which are never applied",
                    condition.name()
                );
            }
        }
    }

    fn run(
        &mut self,
        schedule: &mut SystemSchedule,
        world: &mut World,
        _skip_systems: Option<&FixedBitSet>,
        error_handler: ErrorHandler,
    ) {
        #[cfg(feature = "std")]
        let _serial_query_scope = world
            .get_resource::<crate::query::SerialQueryIteration>()
            .filter(|mode| mode.0)
            .map(|_| crate::query::SerialQueryIteration::enter());

        self.skipped_systems.clear();
        // If stepping is enabled, make sure we skip those systems that should
        // not be run.
        #[cfg(feature = "bevy_debug_stepping")]
        if let Some(skipped_systems) = _skip_systems {
            self.skipped_systems |= skipped_systems;
        }

        #[cfg(feature = "hotpatching")]
        let hotpatch_tick = world
            .get_resource_ref::<HotPatchChanges>()
            .map(|r| r.last_changed())
            .unwrap_or_default();

        self.lab.start(schedule);
        let mut next_set = 0;
        for system_index in 0..self.plan.systems.len() {
            let PlannedSystem {
                first_of_sets,
                has_conditions,
                is_sync_point,
                has_deferred,
            } = self.plan.systems[system_index];

            #[cfg(feature = "trace")]
            let name = schedule.systems[system_index].system.name();
            #[cfg(feature = "trace")]
            let should_run_span = info_span!("check_conditions", name = name.to_string()).entered();

            if first_of_sets > 0 {
                let sets = next_set..next_set + first_of_sets as usize;
                next_set = sets.end;
                self.skip_closed_sets(sets, system_index, schedule, world, error_handler);
            }
            let mut should_run = !self.skipped_systems.contains(system_index);

            let system = &mut schedule.systems[system_index].system;
            if has_conditions {
                should_run &= evaluate_and_fold_conditions(
                    &mut schedule.system_conditions[system_index],
                    world,
                    error_handler,
                    system,
                    false,
                );
            }

            #[cfg(feature = "trace")]
            should_run_span.exit();

            #[cfg(feature = "hotpatching")]
            if hotpatch_tick.is_newer_than(system.get_last_run(), world.change_tick()) {
                system.refresh_hotpatch();
            }

            if !should_run {
                if self.lab.on {
                    let lap = self.lab.lap();
                    let row = &mut self.lab.rows[system_index];
                    row.skip += lap;
                    row.skipped += 1;
                }
                continue;
            }

            if is_sync_point {
                self.apply_deferred(schedule, world);
                continue;
            }

            let f = AssertUnwindSafe(|| {
                if let Err(RunSystemError::Failed(err)) =
                    __rust_begin_short_backtrace::run_without_applying_deferred(system, world)
                {
                    error_handler(
                        err,
                        ErrorContext::System {
                            name: system.name(),
                            last_run: system.get_last_run(),
                        },
                    );
                }
            });

            #[cfg(feature = "std")]
            #[expect(clippy::print_stderr, reason = "Allowed behind `std` feature gate.")]
            {
                if let Err(payload) = std::panic::catch_unwind(f) {
                    eprintln!("Encountered a panic in system `{}`!", system.name());
                    std::panic::resume_unwind(payload);
                }
            }

            #[cfg(not(feature = "std"))]
            {
                (f)();
            }

            if has_deferred {
                self.unapplied_systems.insert(system_index);
            }
            if self.lab.on {
                let lap = self.lab.lap();
                let row = &mut self.lab.rows[system_index];
                row.run += lap;
                row.ran += 1;
            }
        }

        if self.apply_final_deferred {
            self.apply_deferred(schedule, world);
        }
    }

    fn set_apply_final_deferred(&mut self, apply_final_deferred: bool) {
        self.apply_final_deferred = apply_final_deferred;
    }
}

impl SingleThreadedExecutor {
    /// Creates a new single-threaded executor for use in a [`Schedule`].
    ///
    /// [`Schedule`]: crate::schedule::Schedule
    pub const fn new() -> Self {
        Self {
            skipped_systems: FixedBitSet::new(),
            unapplied_systems: FixedBitSet::new(),
            apply_final_deferred: true,
            plan: Plan {
                systems: Vec::new(),
                sets: Vec::new(),
            },
            lab: LabTimes { on: false, runs: 0, total: 0, rows: Vec::new(), last: None },
        }
    }

    /// Evaluates the conditions of `sets` in [`Plan::sets`], and skips the systems of those that fail.
    ///
    /// Out of line, because few systems are the first of a set and the run loop is much shorter without it.
    #[inline(never)]
    fn skip_closed_sets(
        &mut self,
        sets: Range<usize>,
        first_system: usize,
        schedule: &mut SystemSchedule,
        world: &mut World,
        error_handler: ErrorHandler,
    ) {
        for &set_index in &self.plan.sets[sets] {
            let is_open = evaluate_and_fold_conditions(
                &mut schedule.set_conditions[set_index],
                world,
                error_handler,
                &schedule.systems[first_system].system,
                true,
            );
            if !is_open {
                self.skipped_systems
                    .union_with(&schedule.systems_in_sets_with_conditions[set_index]);
            }
        }
    }

    fn apply_deferred(&mut self, schedule: &mut SystemSchedule, world: &mut World) {
        for system_index in self.unapplied_systems.ones() {
            let system = &mut schedule.systems[system_index].system;
            system.apply_deferred(world);
            if self.lab.on {
                let lap = self.lab.lap();
                self.lab.rows[system_index].apply += lap;
            }
        }

        self.unapplied_systems.clear();
    }
}

fn evaluate_and_fold_conditions(
    conditions: &mut [ConditionWithAccess],
    world: &mut World,
    error_handler: ErrorHandler,
    for_system: &ScheduleSystem,
    on_set: bool,
) -> bool {
    #[cfg(feature = "hotpatching")]
    let hotpatch_tick = world
        .get_resource_ref::<HotPatchChanges>()
        .map(|r| r.last_changed())
        .unwrap_or_default();

    let mut all_hold = true;
    // Every one is asked, also after one has failed, so that each can update its own state.
    for ConditionWithAccess { condition, .. } in conditions {
        #[cfg(feature = "hotpatching")]
        if hotpatch_tick.is_newer_than(condition.get_last_run(), world.change_tick()) {
            condition.refresh_hotpatch();
        }
        all_hold &= __rust_begin_short_backtrace::readonly_run(&mut **condition, world)
            .unwrap_or_else(|err| {
                report_failed_condition(err, condition, for_system, on_set, error_handler);
                false
            });
    }
    all_hold
}

/// Out of line, so that the run loop leaves the memory of `for_system` alone unless the system runs.
#[cold]
fn report_failed_condition(
    err: RunSystemError,
    condition: &BoxedCondition,
    for_system: &ScheduleSystem,
    on_set: bool,
    error_handler: ErrorHandler,
) {
    if let RunSystemError::Failed(err) = err {
        error_handler(
            err,
            ErrorContext::RunCondition {
                name: condition.name(),
                last_run: condition.get_last_run(),
                system: for_system.name(),
                on_set,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use alloc::{sync::Arc, vec::Vec};
    use bevy_tasks::{ComputeTaskPool, TaskPool};
    use rand::{rngs::StdRng, RngExt, SeedableRng};
    use std::sync::Mutex;

    use crate::{
        prelude::*,
        schedule::{MultiThreadedExecutor, ScheduleLabel, SingleThreadedExecutor},
    };

    const SYSTEMS: usize = 90;
    const SETS: usize = 14;
    const FLAGS: u32 = 8;

    #[derive(Resource)]
    struct Flags(u32);

    #[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
    enum Sets {
        Order(usize),
        Conditional(usize),
    }

    #[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
    struct Random;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Event {
        Ran(usize),
        Asked(u32),
    }

    type Events = Arc<Mutex<Vec<Event>>>;

    /// One chain of systems in random conditional sets, the same for every call with the same `seed`.
    /// Each system flips a flag that some of the conditions read.
    fn random_schedule(seed: u64, events: &Events) -> Schedule {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut asked = 0;
        let mut condition = |rng: &mut StdRng| {
            let flag = 1 << rng.random_range(0..FLAGS);
            asked += 1;
            let (events, event) = (events.clone(), Event::Asked(asked));
            move |flags: Res<Flags>| {
                events.lock().unwrap().push(event);
                flags.0 & flag != 0
            }
        };

        let mut schedule = Schedule::new(Random);
        for set in 0..SETS {
            let mut config = Sets::Conditional(set).into_configs();
            if set > 0 && rng.random_bool(0.6) {
                config = config.in_set(Sets::Conditional(rng.random_range(0..set)));
            }
            for _ in 0..rng.random_range(0..3) {
                config = config.run_if(condition(&mut rng));
            }
            schedule.configure_sets(config);
        }
        for index in 0..SYSTEMS {
            let events = events.clone();
            let flip = 1 << rng.random_range(0..FLAGS);
            let ran = move || events.lock().unwrap().push(Event::Ran(index));
            let mut config = if rng.random_bool(0.2) {
                (move |mut commands: Commands| {
                    ran();
                    commands.queue(move |world: &mut World| {
                        world.resource_mut::<Flags>().0 ^= flip;
                    });
                })
                .into_configs()
            } else {
                (move |mut flags: ResMut<Flags>| {
                    ran();
                    flags.0 ^= flip;
                })
                .into_configs()
            };
            config = config.in_set(Sets::Order(index));
            if index > 0 {
                config = config.after(Sets::Order(index - 1));
            }
            for _ in 0..rng.random_range(0..4) {
                config = config.in_set(Sets::Conditional(rng.random_range(0..SETS)));
            }
            for _ in 0..rng.random_range(0..3) {
                config = config.run_if(condition(&mut rng));
            }
            schedule.add_systems(config);
        }
        schedule
    }

    /// The multi-threaded executor keeps its own books on sets and conditions. With all systems in
    /// one chain, both have to ask and run the same things in the same order.
    #[test]
    fn asks_and_runs_what_the_multi_threaded_executor_does() {
        ComputeTaskPool::get_or_init(TaskPool::default);
        for seed in 0..if cfg!(miri) { 2 } else { 60 } {
            let [single, multi] = [true, false].map(|single_threaded| {
                let events = Events::default();
                let mut world = World::new();
                world.insert_resource(Flags(0b1011_0110));
                let mut schedule = random_schedule(seed, &events);
                if single_threaded {
                    schedule.set_executor(SingleThreadedExecutor::new());
                } else {
                    schedule.set_executor(MultiThreadedExecutor::new());
                }
                (0..12).for_each(|_| schedule.run(&mut world));
                events.lock().unwrap().clone()
            });
            assert_eq!(single, multi, "seed {seed}");
        }
    }
}
