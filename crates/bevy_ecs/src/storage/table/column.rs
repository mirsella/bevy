use super::*;
use crate::{
    change_detection::MaybeLocation,
    storage::{blob_array::BlobArray, thin_array_ptr::ThinArrayPtr},
};
use alloc::alloc::{alloc, dealloc, handle_alloc_error};
use bevy_utils::OnDrop;
use core::{
    alloc::{Layout, LayoutError},
    mem::needs_drop,
    panic::Location,
    ptr::{self, NonNull},
    slice,
};

/// A type-erased contiguous container for data of a homogeneous type.
///
/// Conceptually, a `Column` is very similar to a type-erased `Box<[T]>`.
/// It also stores the change detection ticks for its components, kept in two separate
/// contiguous arrays internally. An element shares its data across these arrays by using the
/// same index (i.e. the entity at row 3 has it's data at index 3 and its change detection ticks at index 3).
///
/// The components and both arrays of ticks lie in one allocation, see [`Block`]. Most tables hold
/// very few rows, where three small allocations take much more room than one. An app can also have
/// thousands of tables with dozens of columns, so a column only keeps where its components are.
///
/// Like many other low-level storage types, `Column` has a limited and highly unsafe
/// interface. It's highly advised to use higher level types and their safe abstractions
/// instead of working directly with `Column`.
///
/// `Column` does not store its length. This type is used by [`Table`] and [`ComponentSparseSet`],
/// where it can be found.
///
/// [`ComponentSparseSet`]: crate::storage::ComponentSparseSet
#[derive(Debug)]
pub struct Column {
    /// The components, in the allocation described by [`Block`]. The ticks are found from here.
    pub(super) data: BlobArray,
    pub(super) changed_by: MaybeLocation<ThinArrayPtr<UnsafeCell<&'static Location<'static>>>>,
}

/// The allocation of a [`Column`]: the added ticks, then the changed ticks, then the components, with
/// nothing between them. Padding for the alignment of the components comes before the ticks.
struct Block {
    layout: Layout,
    /// Where the components start, in bytes.
    components: usize,
}

impl Block {
    /// # Panics
    /// Panics if the size overflows `isize::MAX` bytes.
    fn new(item_layout: Layout, capacity: NonZeroUsize) -> Self {
        let parts = || -> Result<Self, LayoutError> {
            let ticks = Layout::array::<[UnsafeCell<Tick>; 2]>(capacity.get())?;
            let components = item_layout.repeat_packed(capacity.get())?;
            let (layout, components) = ticks.extend(components)?;
            Ok(Self { layout, components })
        };
        parts().expect("column layout should be valid (arithmetic overflow)")
    }
}

/// Where the ticks of a row lie, counted in ticks from the start of a column's components.
///
/// This is the same in every column of a table, so code that visits many of them works it out once.
#[derive(Clone, Copy)]
pub(super) struct TicksOfRow {
    added: isize,
    changed: isize,
}

impl TicksOfRow {
    /// For `row` in columns with room for `capacity` rows.
    #[inline]
    pub(super) fn new(capacity: usize, row: usize) -> Self {
        debug_assert!(row < capacity);
        // `Block` puts the changed ticks right before the components, and the added ones before those.
        let (capacity, row) = (capacity as isize, row as isize);
        Self {
            added: row - 2 * capacity,
            changed: row - capacity,
        }
    }
}

/// A row that moves to another table, for [`Column::initialize_from_unchecked`].
pub(super) struct MovedRow {
    from: usize,
    to: usize,
    /// The last row of the old table, which takes the place of the one that moves.
    last: usize,
    from_ticks: TicksOfRow,
    to_ticks: TicksOfRow,
    last_ticks: TicksOfRow,
}

impl MovedRow {
    /// For the row `from` in columns with room for `from_capacity` rows, of which `last` is the last
    /// in use, to the row `to` in columns with room for `to_capacity`.
    pub(super) fn new(
        from_capacity: usize,
        from: TableRow,
        last: usize,
        to_capacity: usize,
        to: TableRow,
    ) -> Self {
        debug_assert!(from.index() <= last);
        Self {
            from: from.index(),
            to: to.index(),
            last,
            from_ticks: TicksOfRow::new(from_capacity, from.index()),
            to_ticks: TicksOfRow::new(to_capacity, to.index()),
            last_ticks: TicksOfRow::new(from_capacity, last),
        }
    }
}

impl Column {
    /// Create a new [`Column`] with the given `capacity`.
    pub fn with_capacity(component_info: &ComponentInfo, capacity: usize) -> Self {
        let layout = component_info.layout();
        // SAFETY:
        // * The components stored in this columns will match the information in `component_info`
        // * `ComponentInfo` ensures that `layout().size()` is a multiple of `layout().align()`
        let mut data = unsafe { BlobArray::with_capacity(layout, component_info.drop(), 0) };
        // The ticks end where the components start, also when there are none of either.
        let align = layout.align().max(align_of::<Tick>());
        let dangling = NonZeroUsize::new(align).expect("alignment must be > 0");
        // SAFETY: a capacity of 0 needs no allocation, only an aligned pointer.
        unsafe { data.set_data(NonNull::without_provenance(dangling), 0) };
        let mut column = Self {
            data,
            changed_by: MaybeLocation::new_with(|| ThinArrayPtr::with_capacity(0)),
        };
        if let Some(capacity) = NonZeroUsize::new(capacity) {
            column.alloc(capacity);
        }
        column
    }

    /// Moves the column into `allocation`, without its contents and without freeing the one before.
    ///
    /// # Safety
    /// `allocation` must be an allocation of `block.layout`, where `block` was made for this
    /// column's components and `capacity`.
    unsafe fn set_allocation(&mut self, allocation: *mut u8, block: &Block, capacity: usize) {
        let allocation =
            NonNull::new(allocation).unwrap_or_else(|| handle_alloc_error(block.layout));
        // SAFETY: `Block` gives the components room for `capacity` of them, aligned for them.
        unsafe {
            self.data
                .set_data(allocation.byte_add(block.components), capacity);
        }
    }

    /// Where the added ticks start.
    #[inline]
    fn added_ticks(&self) -> *mut UnsafeCell<Tick> {
        let components = self.data.get_ptr().as_ptr().cast::<UnsafeCell<Tick>>();
        // SAFETY: `Block` puts them right before the changed ticks, which are as many. Without an
        // allocation, the capacity is 0.
        unsafe { components.sub(2 * self.data.capacity()) }
    }

    /// Where the changed ticks start.
    #[inline]
    fn changed_ticks(&self) -> *mut UnsafeCell<Tick> {
        let components = self.data.get_ptr().as_ptr().cast::<UnsafeCell<Tick>>();
        // SAFETY: `Block` puts them right before the components. Without an allocation, the
        // capacity is 0.
        unsafe { components.sub(self.data.capacity()) }
    }

    /// Sets both ticks of a component, which may be uninitialized.
    ///
    /// # Safety
    /// `row` must have been made for the capacity of this column.
    #[inline]
    pub(super) unsafe fn initialize_ticks(&mut self, row: TicksOfRow, ticks: ComponentTicks) {
        debug_assert_eq!(row.changed - row.added, self.data.capacity() as isize);
        let components = self.data.get_ptr_mut().as_ptr().cast::<Tick>();
        // SAFETY: both are in bounds, and `self` is borrowed mutably.
        unsafe {
            components.offset(row.added).write(ticks.added);
            components.offset(row.changed).write(ticks.changed);
        }
    }

    /// Moves the last ticks to `row`, which may be the last one itself.
    ///
    /// # Safety
    /// - `last_element_index` must be the index of the last element.
    /// - `row.index()` <= `last_element_index`
    #[inline]
    unsafe fn swap_remove_ticks(&mut self, last_element_index: usize, row: TableRow) {
        debug_assert!(last_element_index < self.data.capacity());
        // SAFETY: both are in bounds and initialized, and `self` is borrowed mutably.
        unsafe {
            for ticks in [self.added_ticks(), self.changed_ticks()] {
                ptr::copy(ticks.add(last_element_index), ticks.add(row.index()), 1);
            }
        }
    }

    /// Swap-remove and drop the removed element, but the component at `row` must not be the last element.
    ///
    /// # Safety
    /// - `row.as_usize()` < `len`
    /// - `last_element_index` = `len - 1`
    /// - `last_element_index` != `row.as_usize()`
    /// -   The caller should update the `len` to `len - 1`, or immediately initialize another element in the `last_element_index`
    pub(crate) unsafe fn swap_remove_and_drop_unchecked_nonoverlapping(
        &mut self,
        last_element_index: usize,
        row: TableRow,
    ) {
        self.data
            .swap_remove_and_drop_unchecked_nonoverlapping(row.index(), last_element_index);
        self.swap_remove_ticks(last_element_index, row);
        self.changed_by.as_mut().map(|changed_by| {
            changed_by.swap_remove_unchecked_nonoverlapping(row.index(), last_element_index);
        });
    }

    /// Swap-remove the provided row.
    ///
    /// If `DROP` is `true`, the removed element will be dropped as needed.
    ///
    /// If `DROP` is `false`, the removed element will be forgotten.
    ///
    /// # Safety
    /// - `last_element_index` must be the index of the last element.
    /// - `row.index()` <= `last_element_index`
    /// - The caller should update their saved length to reflect the change (decrement it by 1).
    pub(crate) unsafe fn swap_remove_unchecked<const DROP: bool>(
        &mut self,
        last_element_index: usize,
        row: TableRow,
    ) {
        if DROP {
            self.data
                .swap_remove_and_drop_unchecked(row.index(), last_element_index);
        } else {
            _ = self
                .data
                .swap_remove_unchecked(row.index(), last_element_index);
        }
        self.swap_remove_ticks(last_element_index, row);
        self.changed_by.as_mut().map(|changed_by| {
            changed_by.swap_remove_unchecked(row.index(), last_element_index);
        });
    }

    /// Swap-remove and forgets the removed element, but the component at `row` must not be the last element.
    ///
    /// # Safety
    /// - `row.as_usize()` < `len`
    /// - `last_element_index` = `len - 1`
    /// - `last_element_index` != `row.as_usize()`
    /// -   The caller should update the `len` to `len - 1`, or immediately initialize another element in the `last_element_index`
    pub(crate) unsafe fn swap_remove_and_forget_unchecked_nonoverlapping(
        &mut self,
        last_element_index: usize,
        row: TableRow,
    ) -> OwningPtr<'_> {
        self.swap_remove_ticks(last_element_index, row);
        self.changed_by.as_mut().map(|changed_by| {
            changed_by.swap_remove_unchecked_nonoverlapping(row.index(), last_element_index);
        });
        self.data
            .swap_remove_unchecked_nonoverlapping(row.index(), last_element_index)
    }

    /// Moves this [`Column`] into a larger allocation.
    ///
    /// # Panics
    /// - Panics if the any of the new capacity overflows `isize::MAX` bytes.
    /// - Panics if the any of the allocations causes an out-of-memory error.
    ///
    /// # Safety
    /// - `current_capacity` must be the current capacity of this column
    /// - `new_capacity` must not be smaller.
    /// -   The caller should make sure their saved `capacity` value is updated to `new_capacity` after this operation.
    pub(crate) unsafe fn realloc(
        &mut self,
        current_capacity: NonZeroUsize,
        new_capacity: NonZeroUsize,
    ) {
        debug_assert_eq!(current_capacity.get(), self.data.capacity());
        debug_assert!(current_capacity <= new_capacity);
        let item_layout = self.data.layout();
        let before = Block::new(item_layout, current_capacity);
        let after = Block::new(item_layout, new_capacity);
        let count = current_capacity.get();
        let (added, changed) = (self.added_ticks(), self.changed_ticks());
        let components = self.data.get_ptr_mut().as_ptr();
        // SAFETY:
        // - Both sizes are above 0, as ticks have one, and the blocks were made for this column.
        // - The components lie at `before.components` in an allocation of `before.layout`.
        // - Each array has room for `count` elements in both allocations, which are apart.
        unsafe {
            self.set_allocation(alloc(after.layout), &after, new_capacity.get());
            ptr::copy_nonoverlapping(added, self.added_ticks(), count);
            ptr::copy_nonoverlapping(changed, self.changed_ticks(), count);
            ptr::copy_nonoverlapping(
                components,
                self.data.get_ptr_mut().as_ptr(),
                count * item_layout.size(),
            );
            dealloc(components.sub(before.components), before.layout);
        }
        self.changed_by
            .as_mut()
            .map(|changed_by| changed_by.realloc(current_capacity, new_capacity));
    }

    /// Call [`alloc`](std::alloc::alloc) to allocate memory for this [`Column`]
    /// The caller should make sure their saved `capacity` value is updated to `new_capacity` after this operation.
    ///
    /// # Panics
    /// - Panics if the any of the new capacity overflows `isize::MAX` bytes.
    /// - Panics if the any of the allocations causes an out-of-memory error.
    pub(crate) fn alloc(&mut self, new_capacity: NonZeroUsize) {
        let block = Block::new(self.data.layout(), new_capacity);
        // SAFETY: the size is above 0, as ticks have one, and the block was made for this column.
        unsafe { self.set_allocation(alloc(block.layout), &block, new_capacity.get()) };
        self.changed_by
            .as_mut()
            .map(|changed_by| changed_by.alloc(new_capacity));
    }

    /// Writes component data to the column at the given row.
    /// Assumes the slot is uninitialized, drop is not called.
    /// To overwrite existing initialized value, use [`Self::replace`] instead.
    ///
    /// # Safety
    /// - `row.as_usize()` must be in bounds.
    /// - `comp_ptr` holds a component that matches the `component_id`
    #[inline]
    pub(crate) unsafe fn initialize(
        &mut self,
        row: TableRow,
        data: OwningPtr<'_>,
        tick: Tick,
        caller: MaybeLocation,
    ) {
        self.data.initialize_unchecked(row.index(), data);
        let ticks = TicksOfRow::new(self.data.capacity(), row.index());
        self.initialize_ticks(ticks, ComponentTicks::new(tick));
        self.changed_by
            .as_mut()
            .map(|changed_by| changed_by.get_unchecked_mut(row.index()).get_mut())
            .assign(caller);
    }

    /// Overwrites component data to the column at given row. The previous value is dropped.
    ///
    /// # Safety
    /// - There must be a valid initialized value stored at `row`.
    /// - `row.as_usize()` must be in bounds.
    /// - `data` holds a component that matches the `component_id`
    #[inline]
    pub(crate) unsafe fn replace(
        &mut self,
        row: TableRow,
        data: OwningPtr<'_>,
        change_tick: Tick,
        caller: MaybeLocation,
    ) {
        self.data.replace_unchecked(row.index(), data);
        *self.get_changed_tick_unchecked(row).get() = change_tick;
        self.changed_by
            .as_mut()
            .map(|changed_by| changed_by.get_unchecked_mut(row.index()).get_mut())
            .assign(caller);
    }

    /// Removes the element from `other` at the row that moves and inserts it into the current column
    /// to initialize the values at its new row.
    /// Does not do any bounds checking.
    ///
    /// # Safety
    ///  - `other` must have the same data layout as `self`
    ///  - `row` must have been made for the capacities of `other` and `self`
    ///  - The old row and the last one must be in bounds for `other` and initialized to valid values.
    ///  - The new row must be in bounds for `self` and must not be initialized yet.
    ///  - The caller should update the length of `other`, whose last row is no longer initialized.
    #[inline]
    pub(super) unsafe fn initialize_from_unchecked(&mut self, other: &mut Column, row: &MovedRow) {
        debug_assert!(self.data.layout() == other.data.layout());
        debug_assert!(row.last < other.data.capacity() && row.to < self.data.capacity());
        self.changed_by.as_mut().zip(other.changed_by.as_mut()).map(
            |(self_changed_by, other_changed_by)| {
                let changed_by = other_changed_by.swap_remove_unchecked(row.from, row.last);
                self_changed_by.initialize_unchecked(row.to, changed_by);
            },
        );
        let size = self.data.layout().size();
        let from = other.data.get_ptr_mut().as_ptr();
        let to = self.data.get_ptr_mut().as_ptr();
        let replace = row.from != row.last;
        // SAFETY:
        // - The caller promises that all rows are in bounds, and which of them are initialized.
        // - Both columns are borrowed mutably, and rows that differ do not overlap.
        unsafe {
            for (from_row, to_row, last_row) in [
                (
                    row.from_ticks.added,
                    row.to_ticks.added,
                    row.last_ticks.added,
                ),
                (
                    row.from_ticks.changed,
                    row.to_ticks.changed,
                    row.last_ticks.changed,
                ),
            ] {
                let from = from.cast::<Tick>();
                to.cast::<Tick>()
                    .offset(to_row)
                    .write(from.offset(from_row).read());
                if replace {
                    from.offset(from_row).write(from.offset(last_row).read());
                }
            }
            // Many components only mark an entity.
            if size != 0 {
                let component = from.add(row.from * size);
                ptr::copy_nonoverlapping(component, to.add(row.to * size), size);
                if replace {
                    ptr::copy_nonoverlapping(from.add(row.last * size), component, size);
                }
            }
        }
    }

    /// Call [`Tick::check_tick`] on all of the ticks stored in this column.
    ///
    /// # Safety
    /// `len` is the actual length of this column
    #[inline]
    pub(crate) unsafe fn check_change_ticks(&mut self, len: usize, check: CheckChangeTicks) {
        debug_assert!(len <= self.data.capacity());
        for ticks in [self.added_ticks(), self.changed_ticks()] {
            // SAFETY: the first `len` ticks are initialized, and `self` is borrowed mutably.
            for tick in unsafe { slice::from_raw_parts_mut(ticks, len) } {
                tick.get_mut().check_tick(check);
            }
        }
    }

    /// Clear all the components from this column.
    ///
    /// # Safety
    /// - `len` must match the actual length of the column
    /// -   The caller must not use the elements this column's data until [`initializing`](Self::initialize) it again (set `len` to 0).
    pub(crate) unsafe fn clear(&mut self, len: usize) {
        self.data.clear(len);
        self.changed_by
            .as_mut()
            .map(|changed_by| changed_by.clear_elements(len));
    }

    /// Because this method needs parameters, it can't be the implementation of the `Drop` trait.
    /// The owner of this [`Column`] must call this method with the correct information.
    ///
    /// # Safety
    /// - `len` is indeed the length of the column
    /// - `cap` is indeed the capacity of the column
    /// - the data stored in `self` will never be used again
    pub(crate) unsafe fn drop(&mut self, cap: usize, len: usize) {
        const { assert!(!needs_drop::<UnsafeCell<Tick>>()) };
        self.changed_by
            .as_mut()
            .map(|changed_by| changed_by.drop(cap, len));
        if let Some(capacity) = NonZeroUsize::new(cap) {
            let block = Block::new(self.data.layout(), capacity);
            // SAFETY: the components lie there in an allocation of `block.layout`.
            let allocation = unsafe { self.data.get_ptr_mut().as_ptr().sub(block.components) };
            // Also frees it if dropping a component panics.
            // SAFETY: the allocation was made with this layout.
            let _free = OnDrop::new(|| unsafe { dealloc(allocation, block.layout) });
            self.data.clear(len);
            self.data.set_capacity(0);
        }
    }

    /// Drops the last component in this column.
    ///
    /// # Safety
    /// - `last_element_index` is indeed the index of the last element
    /// - the data stored in `last_element_index` will never be used unless properly initialized again.
    pub(crate) unsafe fn drop_last_component(&mut self, last_element_index: usize) {
        const {
            assert!(!needs_drop::<UnsafeCell<Tick>>());
            assert!(!needs_drop::<UnsafeCell<&'static Location<'static>>>());
        }
        self.data.drop_last_element(last_element_index);
    }

    /// Get a slice to the data stored in this [`Column`].
    ///
    /// # Safety
    /// - `T` must match the type of data that's stored in this [`Column`]
    /// - `len` must match the actual length of this column (number of elements stored)
    pub unsafe fn get_data_slice<T>(&self, len: usize) -> &[UnsafeCell<T>] {
        // SAFETY: Upheld by caller
        unsafe { self.data.get_sub_slice(len) }
    }

    /// Get a slice to the added [`ticks`](Tick) in this [`Column`].
    ///
    /// # Safety
    /// - `len` must match the actual length of this column (number of elements stored)
    pub unsafe fn get_added_ticks_slice(&self, len: usize) -> &[UnsafeCell<Tick>] {
        // SAFETY: Upheld by caller
        unsafe { slice::from_raw_parts(self.added_ticks(), len) }
    }

    /// Get a slice to the changed [`ticks`](Tick) in this [`Column`].
    ///
    /// # Safety
    /// - `len` must match the actual length of this column (number of elements stored)
    pub unsafe fn get_changed_ticks_slice(&self, len: usize) -> &[UnsafeCell<Tick>] {
        // SAFETY: Upheld by caller
        unsafe { slice::from_raw_parts(self.changed_ticks(), len) }
    }

    /// Get a slice to the calling locations that last changed each value in this [`Column`]
    ///
    /// # Safety
    /// - `len` must match the actual length of this column (number of elements stored)
    pub unsafe fn get_changed_by_slice(
        &self,
        len: usize,
    ) -> MaybeLocation<&[UnsafeCell<&'static Location<'static>>]> {
        self.changed_by
            .as_ref()
            .map(|changed_by| changed_by.as_slice(len))
    }

    /// Fetches a read-only reference to the data at `row`. This does not
    /// do any bounds checking.
    ///
    /// # Safety
    /// - `row` must be within the range `[0, self.len())`.
    /// - no other mutable reference to the data of the same row can exist at the same time
    #[inline]
    pub unsafe fn get_data_unchecked(&self, row: TableRow) -> Ptr<'_> {
        self.data.get_unchecked(row.index())
    }

    /// Fetches the calling location that last changed the value at `row`.
    ///
    /// This function does not do any bounds checking.
    ///
    /// # Safety
    /// `row` must be within the range `[0, self.len())`.
    #[inline]
    pub unsafe fn get_changed_by_unchecked(
        &self,
        row: TableRow,
    ) -> MaybeLocation<&UnsafeCell<&'static Location<'static>>> {
        self.changed_by
            .as_ref()
            .map(|changed_by| changed_by.get_unchecked(row.index()))
    }

    /// Fetches the "added" change detection tick for the value at `row`.
    /// This function does not do any bounds checking.
    ///
    /// # Safety
    /// `row` must be within the range `[0, self.len())`.
    #[inline]
    pub unsafe fn get_added_tick_unchecked(&self, row: TableRow) -> &UnsafeCell<Tick> {
        // SAFETY: Upheld by caller
        unsafe { &*self.added_ticks().add(row.index()) }
    }

    /// Fetches the "changed" change detection tick for the value at `row`
    /// This function does not do any bounds checking.
    ///
    /// # Safety
    /// `row` must be within the range `[0, self.len())`.
    #[inline]
    pub unsafe fn get_changed_tick_unchecked(&self, row: TableRow) -> &UnsafeCell<Tick> {
        // SAFETY: Upheld by caller
        unsafe { &*self.changed_ticks().add(row.index()) }
    }

    /// Fetches the change detection ticks for the value at `row`.
    /// This function does not do any bounds checking.
    ///
    /// # Safety
    /// `row` must be within the range `[0, self.len())`.
    #[inline]
    pub unsafe fn get_ticks_unchecked(&self, row: TableRow) -> ComponentTicks {
        ComponentTicks {
            added: self.get_added_tick_unchecked(row).read(),
            changed: self.get_changed_tick_unchecked(row).read(),
        }
    }

    /// Returns the drop function for elements of the column,
    /// or `None` if they don't need to be dropped.
    #[inline]
    pub fn get_drop(&self) -> Option<unsafe fn(OwningPtr<'_>)> {
        self.data.get_drop()
    }
}
