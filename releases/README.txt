Historical release records
==========================

This archive covers releases with signed provenance. Current official
installers use the official release page's asset digest. See SECURITY.md.

With Bash and Python 3, from a trusted source checkout, run

    scripts/release_transparency.sh verify
    scripts/verify_release.sh --provenance archive.provenance.json INSTALLER

The second command expects archive.provenance.json.sig next to its record.
Use --sig PATH for a separate signature and --expect-version VERSION to
pin a version. Check the public key in scripts/release-channels.json from
an independently trusted copy. Compare the printed provenance SHA-256 to
the matching platform and version in releases/transparency-log.jsonl.

The first command verifies the internal chain. A saved head from a trusted
copy can also detect truncation or rewriting of a fixed snapshot. Pass
--expect-head HASH when comparing the same snapshot. The log has a single
operator. It cannot independently authenticate the release signing key.

Neither command installs software, signs records or updates the log.
