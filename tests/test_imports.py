def test_core_imports():
    import phasecraft
    import phasecraft.lib.sim.bm24_qaoa_sim
    import phasecraft.experiments.lr_scaling
    import phasecraft.experiments.bm24_saddle_audit_p1
    import phasecraft.experiments.w_saddle


def test_pipeline_entrypoints():
    from phasecraft.experiments.lr_scaling import cli, train_lr_notebook_protocol
    from phasecraft.lib.paths import bm24_qaoa_sim_cli_path, train_lr_cli_path
    from phasecraft.lib.sim import bm24_qaoa_sim

    assert cli.main is train_lr_notebook_protocol.main
    assert bm24_qaoa_sim_cli_path().samefile(bm24_qaoa_sim.__file__)
    assert train_lr_cli_path().samefile(train_lr_notebook_protocol.__file__)
