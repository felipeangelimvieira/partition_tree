//! Allocation-bounded collection types for immutable artifact DTOs.
//!
//! Released DTOs must use [`WireVec`], [`WireString`], and [`WireBytes`] for
//! every sequence, text, and opaque-byte field. In particular, a model DTO
//! must not deserialize an attacker-controlled `Vec<T>` or `String` directly.
//! Test-only benign fixtures may place ordinary strings inside a `WireVec`.

use std::{
    alloc::Layout,
    cell::RefCell,
    fmt::{self, Formatter},
    marker::PhantomData,
    mem::size_of,
    ops::{Deref, DerefMut},
};

use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{Error as _, SeqAccess, Visitor},
};

use super::LoadOptions;

/// Monotonic allocation accounting shared by every phase of one model load.
///
/// The budget counts requested heap bytes cumulatively, even after temporary
/// validation scratch is released. This is deliberately conservative and
/// makes independently small wire/runtime allocations unable to reuse the
/// caller's ceiling.
#[derive(Debug)]
pub(crate) struct LoadBudget {
    limit: u64,
    allocated_bytes: u64,
}

impl LoadBudget {
    pub(crate) fn new(options: &LoadOptions) -> Self {
        Self {
            limit: options.max_allocated_bytes,
            allocated_bytes: 0,
        }
    }

    pub(crate) fn with_used(
        options: &LoadOptions,
        allocated_bytes: u64,
    ) -> Result<Self, super::LoadError> {
        let mut budget = Self::new(options);
        budget.charge_bytes(allocated_bytes)?;
        Ok(budget)
    }

    pub(crate) fn charge_bytes(&mut self, requested: u64) -> Result<(), super::LoadError> {
        let actual = self
            .allocated_bytes
            .checked_add(requested)
            .unwrap_or(u64::MAX);
        if actual > self.limit {
            return Err(super::LoadError::SizeLimitExceeded {
                limit: self.limit,
                actual,
            });
        }
        self.allocated_bytes = actual;
        Ok(())
    }

    pub(crate) fn charge_items<T>(&mut self, len: usize) -> Result<(), super::LoadError> {
        let items = u64::try_from(len).unwrap_or(u64::MAX);
        let item_size = u64::try_from(size_of::<T>().max(1)).unwrap_or(u64::MAX);
        self.charge_bytes(items.checked_mul(item_size).unwrap_or(u64::MAX))
    }

    pub(crate) fn charge_arc<T>(&mut self) -> Result<(), super::LoadError> {
        let requested = Layout::new::<[usize; 2]>()
            .extend(Layout::new::<T>())
            .map(|(layout, _)| layout.pad_to_align().size())
            .unwrap_or(usize::MAX);
        self.charge_bytes(u64::try_from(requested.max(1)).unwrap_or(u64::MAX))
    }

    pub(crate) fn used(&self) -> u64 {
        self.allocated_bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LimitViolation {
    pub(super) limit: u64,
    pub(super) actual: u64,
}

#[derive(Debug)]
struct DecodeBudget {
    max_collection_items: u64,
    max_allocated_bytes: u64,
    allocated_bytes: u64,
    violation: Option<LimitViolation>,
}

thread_local! {
    static DECODE_BUDGET: RefCell<Option<DecodeBudget>> = const { RefCell::new(None) };
}

/// Restores the previous thread-local budget when a decode returns or unwinds.
pub(super) struct DecodeBudgetScope {
    previous: Option<DecodeBudget>,
}

impl DecodeBudgetScope {
    pub(super) fn install(options: &LoadOptions, allocated_bytes: u64) -> Self {
        let budget = DecodeBudget {
            max_collection_items: options.max_collection_items,
            max_allocated_bytes: options.max_allocated_bytes,
            allocated_bytes,
            violation: None,
        };
        let previous = DECODE_BUDGET.with(|slot| slot.replace(Some(budget)));
        Self { previous }
    }

    pub(super) fn take_violation(&self) -> Option<LimitViolation> {
        DECODE_BUDGET.with(|slot| {
            slot.borrow_mut()
                .as_mut()
                .and_then(|budget| budget.violation.take())
        })
    }

    pub(super) fn allocated_bytes(&self) -> u64 {
        DECODE_BUDGET.with(|slot| {
            slot.borrow()
                .as_ref()
                .map_or(u64::MAX, |budget| budget.allocated_bytes)
        })
    }
}

impl Drop for DecodeBudgetScope {
    fn drop(&mut self) {
        DECODE_BUDGET.with(|slot| {
            slot.replace(self.previous.take());
        });
    }
}

fn record_violation(budget: &mut DecodeBudget, limit: u64, actual: u64) {
    if budget.violation.is_none() {
        budget.violation = Some(LimitViolation { limit, actual });
    }
}

fn fail_allocation<E>(budget: &mut DecodeBudget, actual: u64) -> Result<u64, E>
where
    E: serde::de::Error,
{
    record_violation(budget, budget.max_allocated_bytes, actual);
    Err(E::custom("artifact wire allocation limit exceeded"))
}

fn charge_wire_allocation<E>(items: usize, element_size: usize) -> Result<u64, E>
where
    E: serde::de::Error,
{
    DECODE_BUDGET.with(|slot| {
        let mut slot = slot.borrow_mut();
        let budget = slot
            .as_mut()
            .ok_or_else(|| E::custom("artifact wire value decoded without a budget"))?;
        let actual_items = match u64::try_from(items) {
            Ok(actual) => actual,
            Err(_) => {
                record_violation(budget, budget.max_collection_items, u64::MAX);
                return Err(E::custom("artifact wire collection limit exceeded"));
            }
        };
        if actual_items > budget.max_collection_items {
            record_violation(budget, budget.max_collection_items, actual_items);
            return Err(E::custom("artifact wire collection limit exceeded"));
        }

        let element_size = match u64::try_from(element_size.max(1)) {
            Ok(size) => size,
            Err(_) => return fail_allocation(budget, u64::MAX),
        };
        let requested = match actual_items.checked_mul(element_size) {
            Some(bytes) => bytes,
            None => return fail_allocation(budget, u64::MAX),
        };
        let actual = match budget.allocated_bytes.checked_add(requested) {
            Some(actual) => actual,
            None => return fail_allocation(budget, u64::MAX),
        };
        if actual > budget.max_allocated_bytes {
            record_violation(budget, budget.max_allocated_bytes, actual);
            return Err(E::custom("artifact wire allocation limit exceeded"));
        }

        budget.allocated_bytes = actual;
        Ok(actual)
    })
}

fn record_reservation_failure<E>(actual: u64) -> E
where
    E: serde::de::Error,
{
    DECODE_BUDGET.with(|slot| {
        let mut slot = slot.borrow_mut();
        if let Some(budget) = slot.as_mut() {
            record_violation(budget, budget.max_allocated_bytes, actual);
        }
    });
    E::custom("artifact wire allocation could not be reserved")
}

fn reserved_wire_vec<T, E>(len: usize) -> Result<Vec<T>, E>
where
    E: serde::de::Error,
{
    let actual = charge_wire_allocation::<E>(len, size_of::<T>())?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| record_reservation_failure(actual))?;
    Ok(values)
}

fn reject_extra_item<E>(declared_len: usize) -> E
where
    E: serde::de::Error,
{
    let actual = u64::try_from(declared_len)
        .ok()
        .and_then(|len| len.checked_add(1))
        .unwrap_or(u64::MAX);
    DECODE_BUDGET.with(|slot| {
        let mut slot = slot.borrow_mut();
        if let Some(budget) = slot.as_mut() {
            record_violation(budget, budget.max_collection_items, actual);
        }
    });

    E::custom("artifact wire sequence exceeded its declared length")
}

fn missing_size_hint<E>() -> E
where
    E: serde::de::Error,
{
    E::custom("artifact wire sequence is missing an exact length")
}

/// A sequence whose length and preallocation are checked by the artifact decoder.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub(crate) struct WireVec<T>(pub(crate) Vec<T>);

impl<T> WireVec<T> {
    pub(crate) fn into_inner(self) -> Vec<T> {
        self.0
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        &self.0
    }
}

impl<T> From<Vec<T>> for WireVec<T> {
    fn from(value: Vec<T>) -> Self {
        Self(value)
    }
}

impl<T> Deref for WireVec<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T> DerefMut for WireVec<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<T> Serialize for WireVec<T>
where
    T: Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.serialize(serializer)
    }
}

struct WireVecVisitor<T>(PhantomData<T>);

impl<'de, T> Visitor<'de> for WireVecVisitor<T>
where
    T: Deserialize<'de>,
{
    type Value = WireVec<T>;

    fn expecting(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str("an allocation-bounded artifact sequence")
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let len = sequence.size_hint().ok_or_else(missing_size_hint)?;
        let mut values = reserved_wire_vec::<T, A::Error>(len)?;
        while let Some(value) = sequence.next_element()? {
            if values.len() == len {
                return Err(reject_extra_item(len));
            }
            values.push(value);
        }
        Ok(WireVec(values))
    }
}

impl<'de, T> Deserialize<'de> for WireVec<T>
where
    T: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(WireVecVisitor(PhantomData))
    }
}

struct WireBytesVisitor;

impl<'de> Visitor<'de> for WireBytesVisitor {
    type Value = Vec<u8>;

    fn expecting(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str("allocation-bounded artifact bytes")
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let len = sequence.size_hint().ok_or_else(missing_size_hint)?;
        let mut bytes = reserved_wire_vec::<u8, A::Error>(len)?;
        while let Some(byte) = sequence.next_element()? {
            if bytes.len() == len {
                return Err(reject_extra_item(len));
            }
            bytes.push(byte);
        }
        Ok(bytes)
    }
}

/// UTF-8 text whose byte length and preallocation are checked before decoding.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub(crate) struct WireString(pub(crate) String);

impl WireString {
    pub(crate) fn into_inner(self) -> String {
        self.0
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<String> for WireString {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for WireString {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl Deref for WireString {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl Serialize for WireString {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_bytes(self.0.as_bytes())
    }
}

impl<'de> Deserialize<'de> for WireString {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let bytes = deserializer.deserialize_seq(WireBytesVisitor)?;
        String::from_utf8(bytes)
            .map(Self)
            .map_err(|_| D::Error::custom("artifact wire string is not valid UTF-8"))
    }
}

/// Opaque bytes whose length and preallocation are checked before decoding.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub(crate) struct WireBytes(pub(crate) Vec<u8>);

impl WireBytes {
    pub(crate) fn into_inner(self) -> Vec<u8> {
        self.0
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

impl From<Vec<u8>> for WireBytes {
    fn from(value: Vec<u8>) -> Self {
        Self(value)
    }
}

impl Deref for WireBytes {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for WireBytes {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Serialize for WireBytes {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_bytes(&self.0)
    }
}

impl<'de> Deserialize<'de> for WireBytes {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(WireBytesVisitor).map(Self)
    }
}
