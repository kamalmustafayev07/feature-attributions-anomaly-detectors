# Reproduction log

How we checked that our results can be repeated. The main results come from an HP ProBook laptop with an Intel Core Ultra 5 225U and Ubuntu 26.04.1.

**Two laptops.** We also ran the main run and both ablations on another laptop with a different processor and operating system (Windows 11). Everything ran on the CPU there too. We compared the result files with `scripts/compare_results.py`, which allows differences of at most 1e-6, or 1e-3 where KernelSHAP is involved. There were 0 mismatches in all three runs. The extension was not run on this laptop.

**Docker.** We cloned the repository again, built the image and ran all steps for Isolation Forest, on the same laptop as the main run. All 50 tests passed and the run took about 3 minutes. Every Isolation Forest result matched our main run within 1e-6, and the verdicts were the same. The compare script still listed 46 files. These are files of the detectors we did not run in Docker, or shared files that also contain those detectors. We did not run One-Class SVM, the ablations or the extension in Docker. The reason is time: Isolation Forest takes about 3 minutes, but One-Class SVM needs about 3 hours because KernelSHAP is slow.

The commands are in the README. To compare two result folders, use `scripts/compare_results.py`.
