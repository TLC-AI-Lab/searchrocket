---
title: router-dns-v2
date: 2026-03-14
---
# Home router DNS (current)

DNS moved to a small resolver container on the NAS (192.0.2.17, port 53). The router now
hands out 192.0.2.17 as the only DNS server; upstream is DNS-over-TLS. Ad blocking is on.
