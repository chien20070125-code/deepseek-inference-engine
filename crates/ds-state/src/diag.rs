//! One diagnostics line per request: counts only, never text or token ids.

use crate::seats::SeatOpen;
use crate::store::*;

impl Store {
    pub fn diag_line(&self, r: &Resume, open: Option<&SeatOpen>) -> String {
        let kind = match r.restore.kind {
            RestoreKind::Root => "root",
            RestoreKind::M => "M",
            RestoreKind::F => "F",
        };
        let (seat, reuse, swap, ev) = match open {
            Some(o) => (o.seat as i64, o.seat_reuse, r.match_len.saturating_sub(o.seat_reuse), o.evicted),
            None => (-1, 0, 0, false),
        };
        format!(
            "state n={} match={} first_diff={} cause={:?} restore={}@{} reread={} cost={:.0} seat={} seat_reuse={} swap_rows={} seat_evicted={} \
             blocks={} points={} ram_mb={:.1} disk_mb={:.1} seats_busy={}/{}",
            r.n,
            r.match_len,
            r.raw_match,
            r.cause,
            kind,
            r.restore.pos,
            r.reread,
            r.cost,
            seat,
            reuse,
            swap,
            ev,
            self.node_count(),
            self.point_count(),
            self.ram_bytes() as f64 / 1048576.0,
            self.disk_bytes() as f64 / 1048576.0,
            self.seats_in_use(),
            self.cfg.seats,
        )
    }
}
