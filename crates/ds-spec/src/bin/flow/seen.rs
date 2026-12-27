//! What a log or a simulation shows of the rounds of a reply.

#[derive(Clone, Default, Debug, PartialEq)]
pub struct Seen {
    pub tokens: usize,
    pub rounds: usize,
    /// Rounds whose guess was right.
    pub hits: usize,
    /// ms, and those of the rounds behind a wrong guess (or none) and behind a right one, with their number.
    pub total: f64,
    pub behind: [(f64, usize); 2],
    last: Option<(f64, bool)>,
}

impl Seen {
    /// A check at `t` that gave so many tokens.
    pub fn round(&mut self, t: f64, tokens: usize, right: bool) {
        if let Some((l, r)) = self.last {
            let b = &mut self.behind[r as usize];
            *b = (b.0 + t - l, b.1 + 1);
        }
        self.last = Some((t, right));
        self.tokens += tokens;
        self.rounds += 1;
        self.hits += right as usize;
    }

    /// The reply that was begun at `t` is over.
    pub fn end(&mut self, t: f64) {
        self.total += self.last.take().map_or(0.0, |l| l.0 - t);
    }

    pub fn add(&mut self, o: &Seen) {
        (self.tokens, self.rounds, self.hits, self.total) = (self.tokens + o.tokens, self.rounds + o.rounds, self.hits + o.hits, self.total + o.total);
        (0..2).for_each(|i| self.behind[i] = (self.behind[i].0 + o.behind[i].0, self.behind[i].1 + o.behind[i].1));
    }

    /// Tokens a second.
    pub fn rate(&self) -> f64 {
        1e3 * self.tokens as f64 / self.total
    }

    pub fn line(&self) -> String {
        let n = self.rounds as f64;
        let ms = |i: usize| self.behind[i].0 / self.behind[i].1.max(1) as f64;
        format!(
            "{:5.1} tokens a second, {:.3} a round of {:.2} ms; guesses right in {:.1} % of the rounds; a round behind a right one {:.2} ms, behind others {:.2}",
            self.rate(), self.tokens as f64 / n, self.total / n, 100.0 * self.hits as f64 / n, ms(1), ms(0)
        )
    }
}
