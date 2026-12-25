# Model Companion for Forge Neo

An extension for [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) that fetches names, base models,
trigger words, descriptions and preview images for your models from [Civitai](https://civitai.red/) and shows them on the
model cards. It works for checkpoints, LoRAs, VAEs and embeddings.

> [!NOTE]
> **This project is vibe coded.** The changes were written by an AI (Claude Code) and tested on one PC.
> Expect rough edges, and please report problems in the issues.

**Based on [Models Info](https://github.com/Squibeel/models-info) by [Squibeel](https://github.com/Squibeel)**,
version 3.3.0, commit [`7c93833`](https://github.com/Squibeel/models-info/commit/7c93833c3e64d746e527dc2c3062cc149f735818).
This is a modified version, see [Changes](#changes). It is an unofficial community project and is not affiliated with or
endorsed by Squibeel, Civitai or the Forge Neo developers.

![Model cards with base model, version and update badges](docs/cards.jpg)

## Features

- **Scan** finds your models on Civitai by file hash and saves the info and one preview image next to each model
- Badges for base model and version, and a filter by base model
- **Updates** looks for newer versions. Other formats (FP8, BF16, GGUF), editions (Base, Turbo) and versions for another
  base model are not reported as updates, nor is a new checkpoint for the VAE that came with it
- Buttons on each card: open the model page, add trigger words, show the description, edit, rename, delete
- Your own preview image, or none at all; scans never replace an existing preview
- Load info and preview from a Civitai link, for files that Civitai does not find by hash
- LoRAs that are not on Civitai are recognized from their file header where possible
- Optional sorting of LoRAs into folders such as Character, Style or Clothing
- Trigger words and description are also written to Forge's own `<model>.json`
- The list of base models comes from Civitai, so new ones appear without an update of the extension

## Installation

1. In Forge Neo, open **Extensions → Install from URL** and paste the address of this repository.
   Or clone the repository into the `extensions` folder.
2. If the original Models Info is installed, disable it. Both use the same internal addresses and cannot run together.
   Its saved data and settings keep working.
3. Restart Forge Neo.

Forge Neo has no tab for VAEs. If another extension adds one (its id must contain `vae`), the VAE cards there get the same
features.

## Usage

Open the **Checkpoints**, **Lora** or **Textual Inversion** tab and click **Scan**. The first scan reads every file once to
calculate its hash, which takes a while for large models. Each tab is scanned separately.

| Button | What it does |
|---|---|
| 🌐 | Opens the model page |
| 🏷️ | Adds the trigger words to the prompt |
| ℹ️ | Shows description, tags and details |
| ⚙️ | Edits base model, version, trigger words, link and preview |
| ✏️ | Renames the model and its files |
| 🗑️ | Deletes the model and its files **from the disk** |

<img src="docs/edit-dialog.jpg" alt="Edit dialog" width="400">

In the edit dialog:

- **Load info & preview from this URL on Save** takes the data from a Civitai model page. A direct link to an image only
  loads the preview.
- **No preview** deletes the preview and never downloads one for this model again.
- Values you enter by hand are kept for models that are not on Civitai. For models found by a scan, Civitai's data wins.

### Settings

Under **Settings → Model Companion**:

- **Civitai API Key**: optional, public models are found without one
- **Preview Image Width** and **Maximum NSFW level** for previews
- **Auto-sort LoRA into category subfolders**: off by default, moves files
- Which buttons are shown on the cards

### What is sent to the internet

A scan sends the SHA-256 hashes of your model files to Civitai (civitai.red, and civitai.com if nothing is found there).
An update check sends the Civitai ids of your models. If you enter an API key, it is sent along with these requests.

## Tested with

Forge Neo (commit `8b582a82`, 2026-12-19) on Windows 11 with Python 3.13, in a Chromium-based browser, on one PC.
This release was checked in a running Forge Neo without generating images:

- Scan and update check for LoRAs, embeddings and a VAE; for checkpoints only with a dummy file that is not on Civitai
- Base model from the file header, for a LoRA that is not on Civitai
- Badges, filter by base model, description window, trigger words, edit dialog, settings page
- Loading info and preview from a Civitai link, **No preview**, rename, delete

Sorting of LoRAs was tested outside of Forge Neo with a small test file.

Not tested in this release: a Civitai API key, large model collections, img2img, other browsers, Linux and macOS,
other versions of the WebUI.

## Changes

Changes compared to Models Info 3.3.0:

| Date | Change |
|---|---|
| 2026-11-13 | VAEs and embeddings get the same features as checkpoints and LoRAs; more LoRA categories; list of base models from Civitai |
| 2026-11-13 | Civitai works without an API key and always through civitai.red; a hash that belongs to a bundled VAE is described as that VAE |
| 2026-11-13 | Update check ignores other formats of the installed version |
| 2026-11-21 | GGUF checkpoints; values entered by hand survive a scan; fallback to civitai.com; description window |
| 2026-11-22 | Own preview images, one preview per model, **No preview**, info and preview from a link |
| 2026-11-22 | Update check ignores other base models and editions |
| 2026-12-24 | Renamed to Model Companion, version 1.0.0; Arc en Ciel support, unused code and the original images removed |
| 2026-12-24 | Fixed: the edit dialog could save a wrong base model if it was opened before the list had loaded |
| 2026-12-25 | Update check ignores new versions of a checkpoint for a VAE that was only attached to it |

## Credits

- [Squibeel](https://github.com/Squibeel) for [Models Info](https://github.com/Squibeel/models-info), which this extension is built on
- [Haoming02](https://github.com/Haoming02/sd-webui-forge-classic) for Forge Neo, and
  [lllyasviel](https://github.com/lllyasviel/stable-diffusion-webui-forge) and
  [AUTOMATIC1111](https://github.com/AUTOMATIC1111/stable-diffusion-webui) for the projects it is built on
- [Civitai](https://civitai.com/) for the public API

## License

[MIT](LICENSE), the same license as Models Info. The original copyright notice is kept unchanged; it does not name a holder.
