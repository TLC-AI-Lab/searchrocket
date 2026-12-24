---
title: nightly-backup
date: 2026-02-11
---
# Nightly backup

The workstation runs restic every night from `nightly-backup.timer` at 02:30. The repository
lives on the NAS at 192.0.2.17 under /srv/restic. Retention is 7 daily, 4 weekly, 6 monthly.

If the timer is missed (laptop asleep), `Persistent=true` makes systemd run it at the next boot.
See [[restore-drill]] for how a restore is tested.
