use ec_fdtd_3d::setups::DipoleConfig;
use visualiser::{LaunchOptions, init_wgpu_blocking, launch_driver};
use visualiser_ui::{
    driver::PresetDriver,
    setup_config::{ExcitationConfig, SetupKind, SetupPreset},
};

fn main() -> anyhow::Result<()> {
    env_logger::init();

    let ctx = init_wgpu_blocking()?;
    let initial_preset = SetupPreset::Dipole(DipoleConfig::default());
    let initial_excitation = ExcitationConfig::for_setup(SetupKind::Dipole);

    let driver = PresetDriver::new(
        ctx.device.clone(),
        ctx.queue.clone(),
        initial_preset,
        initial_excitation,
    )
    .map_err(anyhow::Error::msg)?;

    let _ = launch_driver(&ctx, driver, LaunchOptions::default())?;
    Ok(())
}
