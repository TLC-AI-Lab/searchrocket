---
title: restore-drill
date: 2026-02-20
---
# Restore drill

Once a month, restore one random folder from the nightly backup into /tmp/restore-test and
diff it against the live copy. The last drill found that the photo folder was excluded by
an overly broad glob. Fixed by narrowing the exclude to `*.tmp`.
Linked from [[nightly-backup]].
