# Put this package on GitHub

The repository files are ready locally. No remote repository was created or published by this package.

1. Extract `RhythmGuard-software.zip`, then follow the README installation and run `verify`, `demo` and `report` on your laptop.
2. Review `LICENSE_NOTE.md`, team authorship, acknowledgments and permission to share saved artifacts. Keep raw data and private paths out of new public documentation. Some preserved archival receipts contain historical machine paths; review these before public publication. Choose the repository visibility accordingly.
3. Create an empty GitHub repository, for example `RhythmGuard-software`. Avoid adding an initial README if pushing this local folder into an empty remote.
4. Open a terminal inside the extracted project folder and run the following, replacing `YOUR_USERNAME` with your actual account:

```bash
git init
git add .
git status
git commit -m "Add reproducible ECG software baseline and reports"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/RhythmGuard-software.git
git push -u origin main
```

5. Confirm GitHub displays `README.md`, source code, configuration and example report files. The HTML report can be downloaded and opened locally; GitHub's file viewer does not execute it as a website.
6. Clone into a different directory and repeat the quick start. This checks that your installation does not depend on the original project path.

`.gitignore` excludes the virtual environment, raw/prepared data and new run folders. It intentionally retains the fixed reference artifacts and curated example outputs. `SHA256SUMS.txt` is a packaging snapshot; regenerate it when intentionally releasing changed files. Hashes establish file consistency, not independent scientific validation.

For later releases, attach the tested ZIP and its SHA-256 digest to a tagged release and record the code revision in new experiment reports. Keep new experimental results in separate run directories; never relabel changed protocols as the fixed reference baseline.

GitHub documentation: https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository and https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github .
