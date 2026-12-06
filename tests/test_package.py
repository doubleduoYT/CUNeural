from scripts.package_windows import check


def test_package_filter_blocks_game_and_secrets():
    for bad in ("game/CasualtiesUnknown.exe", "x/CasualtiesUnknown_Data/Managed/A.dll", "runs/winbridge/private/raw.json",
                "configs/keys/diag_private.pem", "BepInEx/plugins/CUNeuralBridge.dll", "a/private_diagnostics.tgz.enc"):
        assert not check(bad), bad
    for ok in ("cuneural/actions.py", "mod/CUNeuralBridge/Plugin.cs", "configs/keys/private_diagnostics_pub.pem",
               "windows/install.ps1"):
        assert check(ok), ok
