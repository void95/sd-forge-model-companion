import launch

if not launch.is_installed("aiohttp"):
    launch.run_pip("install aiohttp", "requirements for Model Companion")

if not launch.is_installed("PIL"):
    launch.run_pip("install Pillow", "requirements for Model Companion")
