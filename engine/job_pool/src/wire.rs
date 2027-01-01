//! Jobs and results as bytes, for Web Workers: MessagePack. It is binary, so numbers stay exact, and it says what it
//! holds, which the types that are also saved as JSON need.
//!
//! @design(web_workers#sending-data)

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use serde::{Serialize, de::DeserializeOwned};

use crate::{
    Job, JobContext, JobError,
    handle::JobResult,
    shared::{AnyShared, collect_seen},
};

pub(crate) struct Encoded {
    pub bytes: Vec<u8>,
    /// The shared data in it, of which only the number is in `bytes`.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub shared: Vec<Arc<dyn AnyShared>>,
}

pub(crate) fn encode(value: &impl Serialize) -> Result<Encoded, String> {
    let (bytes, shared) = collect_seen(|| rmp_serde::to_vec_named(value));
    Ok(Encoded { bytes: bytes.map_err(|e| format!("it can't be sent: {e}"))?, shared })
}

pub(crate) fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
    rmp_serde::from_slice(bytes).map_err(|e| format!("it can't be read: {e}"))
}

/// `value` as it is after it was sent to a Web Worker, for tests.
pub fn copy_through_bytes<T: Serialize + DeserializeOwned>(value: &T) -> Result<T, String> {
    decode(&encode(value)?.bytes)
}

pub(crate) type RunBytes = fn(&[u8]) -> Result<Vec<u8>, String>;
static JOBS: Mutex<BTreeMap<&'static str, RunBytes>> = Mutex::new(BTreeMap::new());

/// Lets Web Workers run `J`. Without it, they say that the job crashed.
pub fn register<J: Job>() {
    JOBS.lock().unwrap_or_else(|e| e.into_inner()).insert(J::NAME, run_bytes::<J>);
}

/// The names of all registered jobs.
pub fn registered() -> Vec<&'static str> {
    JOBS.lock().unwrap_or_else(|e| e.into_inner()).keys().copied().collect()
}

/// Runs a job on this thread. The result is that of [`decode_result`].
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub(crate) fn run_named(name: &str, bytes: &[u8]) -> Result<Vec<u8>, String> {
    let run = JOBS.lock().unwrap_or_else(|e| e.into_inner()).get(name).copied();
    run.ok_or_else(|| format!("the job '{name}' isn't registered"))?(bytes)
}

fn run_bytes<J: Job>(bytes: &[u8]) -> Result<Vec<u8>, String> {
    scope::scope!(J::NAME);
    let job = {
        scope::scope!("read the job");
        decode::<J>(bytes)?
    };
    let result: JobResult<J> = job.run(&JobContext::default());
    scope::scope!("write the result");
    Ok(encode(&result)?.bytes)
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub(crate) fn decode_result<J: Job>(bytes: Result<Vec<u8>, String>) -> JobResult<J> {
    bytes.and_then(|bytes| decode::<JobResult<J>>(&bytes)).unwrap_or_else(|why| Err(JobError::Crashed(why)))
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;
    use crate::{Shared, SharedData, register_shared, shared::receive};

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Numbers(Vec<f64>);

    impl SharedData for Numbers {
        const NAME: &'static str = "numbers";
    }

    #[derive(Serialize, Deserialize)]
    struct Sum {
        of: Shared<Numbers>,
        times: f64,
    }

    impl Job for Sum {
        const NAME: &'static str = "sum";
        type Output = f64;
        type Error = String;

        fn run(self, _: &JobContext) -> Result<f64, JobError<String>> {
            let sum = self.times * self.of.0.iter().sum::<f64>();
            if sum.is_finite() { Ok(sum) } else { Err(JobError::Failed("too large".to_owned())) }
        }
    }

    #[test]
    fn a_job_runs_from_its_bytes() {
        register::<Sum>();
        let of = Shared::new(Numbers(vec![0.1, 0.2, 0.3]));
        let run = |times| {
            let encoded = encode(&Sum { of: of.clone(), times }).unwrap();
            assert_eq!(encoded.shared.len(), 1);
            decode_result::<Sum>(run_named("sum", &encoded.bytes))
        };
        assert_eq!(run(1.0), Ok(0.1 + 0.2 + 0.3), "to the last digit");
        assert_eq!(run(f64::INFINITY), Err(JobError::Failed("too large".to_owned())));
        assert!(matches!(decode_result::<Sum>(run_named("sum", b"?")), Err(JobError::Crashed(_))));
        assert!(matches!(decode_result::<Sum>(run_named("nothing", b"")), Err(JobError::Crashed(_))));
    }

    #[test]
    fn shared_data_lives_as_long_as_somebody_needs_it() {
        register_shared::<Numbers>();
        let there = Shared::new(Numbers(vec![1.0]));
        let bytes = encode(&there).unwrap().bytes;
        assert_eq!(*decode::<Shared<Numbers>>(&bytes).unwrap(), *there);
        // A worker gets the data under the number that the page gave it
        let id = 1 << 40;
        let kept = receive(id, "numbers", &encode(&*there).unwrap().bytes).unwrap();
        let there_too: Shared<Numbers> = decode(&encode(&id).unwrap().bytes).unwrap();
        assert_eq!(*there_too, *there);
        drop((there_too, kept));
        assert!(decode::<Shared<Numbers>>(&encode(&id).unwrap().bytes).is_err());
        drop(there);
        assert!(decode::<Shared<Numbers>>(&bytes).is_err());
    }
}
