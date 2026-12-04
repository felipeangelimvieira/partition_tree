//! The heap meter observes all threads, so its self-test needs a dedicated process.
#[path = "performance/heap.rs"]
mod heap;

#[test]
fn heap_meter_captures_temporary_worker_allocations() {
    let (_, peak) = heap::measure(|| {
        std::thread::spawn(|| {
            std::hint::black_box(vec![0_u8; 2 << 20]);
        })
        .join()
        .unwrap();
    });
    assert!(
        peak >= 2 << 20,
        "temporary 2 MiB allocation peaked at {peak} bytes"
    );
    let (_, next) = heap::measure(|| {
        std::hint::black_box(vec![0_u8; 4096]);
    });
    assert!(
        (4096..(2 << 20)).contains(&next),
        "next phase peaked at {next} bytes"
    );
}
