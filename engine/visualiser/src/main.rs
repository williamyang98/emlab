use ec_fdtd_scenarios::ScenarioId;
use visualiser::{LaunchOptions, init_wgpu_blocking, launch_driver};
use visualiser_ui::scenario_ui::ScenarioDriver;

fn main() -> anyhow::Result<()> {
    env_logger::init();

    let ctx = init_wgpu_blocking()?;
    let driver = ScenarioDriver::new(
        ctx.device.clone(),
        ctx.queue.clone(),
        ScenarioId::Microstrip50OhmFr4,
    )
    .map_err(anyhow::Error::msg)?;

    let options = LaunchOptions {
        window_title: "EC-FDTD 3D Validation Workbench".to_owned(),
        initial_size: Some([1440.0, 900.0]),
        ..LaunchOptions::default()
    };

    let _ = launch_driver(&ctx, driver, options)?;
    Ok(())
}
