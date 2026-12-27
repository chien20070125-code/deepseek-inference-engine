//! What the conversations on the disk begin with: a tree of units, to find the longest beginning of a prompt among some hundred thousand files
//! ([`crate::keep`]) in the time that one comparison of the prompt takes. Units that several conversations begin with are there once.

use std::collections::BTreeMap;

/// A file: when it was used, and its number.
pub(crate) type Used = (u64, u64);

/// Units in a row, four bytes each. They end where a file ends or conversations part.
#[derive(Default)]
struct Node {
    up: u32,
    /// Position behind them.
    end: usize,
    ids: Box<[u32]>,
    /// The nodes behind this one, by their first units.
    next: BTreeMap<u32, u32>,
    /// The files that end here.
    files: Vec<Used>,
    /// Of these and those that end further on, the one that was used last.
    last: Used,
}

pub(crate) struct Tree {
    /// The first one is the beginning, without units.
    nodes: Vec<Node>,
    free: Vec<u32>,
}

impl Tree {
    pub(crate) fn new() -> Tree {
        Tree { nodes: vec![Node::default()], free: Vec::new() }
    }

    fn n(&self, k: u32) -> &Node {
        &self.nodes[k as usize]
    }

    fn m(&mut self, k: u32) -> &mut Node {
        &mut self.nodes[k as usize]
    }

    /// Position where node `k` ends.
    pub(crate) fn end(&self, k: u32) -> usize {
        self.n(k).end
    }

    /// The file that was used last of all that have the units up to the end of `k`.
    pub(crate) fn last(&self, k: u32) -> u64 {
        self.n(k).last.1
    }

    /// How many units of `ids` are there from the beginning on, and the node in which that ends.
    pub(crate) fn find(&self, ids: &[u32]) -> (usize, u32) {
        self.follow(0, 0, ids)
    }

    /// From position `at` in `k` along `ids` as far as they are there: the position, and its node.
    fn follow(&self, mut k: u32, mut at: usize, mut ids: &[u32]) -> (usize, u32) {
        loop {
            let x = self.n(k);
            let rest = &x.ids[x.ids.len() - (x.end - at)..];
            let same = rest.iter().zip(ids).take_while(|(a, b)| a == b).count();
            (at, ids) = (at + same, &ids[same..]);
            match ids.first().filter(|_| same == rest.len()).and_then(|u| x.next.get(u)) {
                Some(&n) => k = n,
                None => return (at, k),
            }
        }
    }

    /// The node on the way to `k` that has the unit before position `at`.
    pub(crate) fn on(&self, mut k: u32, at: usize) -> u32 {
        while k != 0 && self.n(k).end - self.n(k).ids.len() >= at {
            k = self.n(k).up;
        }
        k
    }

    fn put(&mut self, x: Node) -> u32 {
        match self.free.pop() {
            Some(k) => {
                *self.m(k) = x;
                k
            }
            None => {
                self.nodes.push(x);
                self.nodes.len() as u32 - 1
            }
        }
    }

    /// Put in a file whose units `ids` go on from position `at` on the way to `k`; returns the node where it ends.
    pub(crate) fn insert(&mut self, k: u32, at: usize, ids: &[u32], file: Used) -> u32 {
        let (to, mut k) = self.follow(self.on(k, at), at, ids);
        let more = self.end(k) - to;
        if more > 0 {
            k = self.cut(k, more);
        }
        if let Some(&first) = ids.get(to - at) {
            let new = self.put(Node { up: k, end: at + ids.len(), ids: ids[to - at..].into(), ..Node::default() });
            self.m(k).next.insert(first, new);
            k = new;
        }
        self.m(k).files.push(file);
        self.raise(k, file);
        k
    }

    /// Divide a node before its last `more` units; returns the first part, which is a new one.
    fn cut(&mut self, k: u32, more: usize) -> u32 {
        let x = self.m(k);
        let (a, b) = x.ids.split_at(x.ids.len() - more);
        let (a, b): (Box<[u32]>, Box<[u32]>) = (a.into(), b.into());
        let (up, first) = (x.up, a[0]);
        let part = Node { up, end: x.end - more, ids: a, next: [(b[0], k)].into(), files: Vec::new(), last: x.last };
        x.ids = b;
        let new = self.put(part);
        self.m(k).up = new;
        self.m(up).next.insert(first, new);
        new
    }

    /// A file that ends at `k` was used.
    pub(crate) fn touch(&mut self, k: u32, file: Used) {
        let Some(f) = self.m(k).files.iter_mut().find(|f| f.1 == file.1) else { return };
        if file < std::mem::replace(f, file) {
            self.lower(k, file.1); // the clock was put back
        }
        self.raise(k, file);
    }

    fn raise(&mut self, mut k: u32, file: Used) {
        while self.n(k).last < file {
            self.m(k).last = file;
            k = self.n(k).up;
        }
    }

    /// File `id` is not the last one any more where it was that, or was used at another time.
    fn lower(&mut self, mut k: u32, id: u64) {
        while self.n(k).last.1 == id {
            let x = self.n(k);
            let last = x.files.iter().copied().chain(x.next.values().map(|&n| self.n(n).last)).max().unwrap_or_default();
            let up = x.up;
            self.m(k).last = last;
            if k == 0 {
                break;
            }
            k = up;
        }
    }

    /// Take out a file that ends at `k`, and the units that no other one has.
    pub(crate) fn remove(&mut self, mut k: u32, id: u64) {
        self.m(k).files.retain(|f| f.1 != id);
        self.lower(k, id);
        while k != 0 && self.n(k).files.is_empty() && self.n(k).next.len() < 2 {
            let x = std::mem::take(self.m(k));
            self.free.push(k);
            if let Some(&n) = x.next.values().next() {
                // only one goes on from here: they are one
                let y = self.m(n);
                y.ids = [&x.ids[..], &y.ids[..]].concat().into();
                y.up = x.up;
                self.m(x.up).next.insert(x.ids[0], n);
                break;
            }
            self.m(x.up).next.remove(&x.ids[0]);
            k = x.up;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    impl Tree {
        /// All that is in it, whatever the order in which it came.
        fn all(&self, k: u32, at: usize) -> String {
            let x = self.n(k);
            assert_eq!(x.end, at + x.ids.len());
            assert!(k == 0 || !x.files.is_empty() || x.next.len() > 1, "a node that is of no use");
            let mut files = x.files.clone();
            files.sort();
            let next: Vec<_> = x.next.iter().map(|(&first, &n)| {
                assert!(self.n(n).up == k && self.n(n).ids[0] == first);
                self.all(n, x.end)
            }).collect();
            format!("{:?} {files:?} {:?} [{}]", x.ids, x.last, next.join(", "))
        }
    }

    /// Files as a store has them, put in, used and taken out again at random; what is found is what a look at every file finds, and the tree is
    /// the one that the files that are left make.
    #[test]
    fn the_tree_finds_what_a_look_at_all_files_finds() {
        let mut x = 1u64;
        let mut draw = move |n: usize| {
            (x ^= x << 13, x ^= x >> 7, x ^= x << 17);
            (x % n as u64) as usize
        };
        let (mut found, mut inside) = (0, 0);
        for round in 0..300 {
            // few different units, so that conversations have much in common
            let kinds = 1 + round % 4;
            let mut t = Tree::new();
            // number: the file before it, from, all units up to its end, its node, when it was used
            let mut files: HashMap<u64, (u64, usize, Vec<u32>, u32, u64)> = HashMap::new();
            for id in 1..=(1 + draw(40)) as u64 {
                let mut before: Vec<u64> = files.keys().copied().collect();
                before.sort();
                let parent = if before.is_empty() || draw(3) == 0 { 0 } else { before[draw(before.len())] };
                let (least, node, has) = files.get(&parent).map_or((0, 0, Vec::new()), |p| (p.1 + 1, p.3, p.2.clone()));
                let from = if parent == 0 { 0 } else { least + draw(has.len() + 1 - least) };
                let new: Vec<u32> = (0..1 + draw(12)).map(|_| draw(kinds) as u32).collect();
                let used = draw(50) as u64;
                let node = t.insert(node, from, &new, (used, id));
                files.insert(id, (parent, from, [&has[..from], &new].concat(), node, used));
                if draw(3) == 0 {
                    let id = 1 + draw(id as usize) as u64;
                    if let Some(f) = files.get_mut(&id) {
                        f.4 = draw(60) as u64;
                        t.touch(f.3, (f.4, id));
                    }
                }
                if draw(4) == 0 {
                    // one that nothing goes on from
                    let ends: Vec<u64> = files.keys().copied().filter(|id| files.values().all(|f| f.0 != *id)).collect();
                    let id = *ends.iter().min().unwrap();
                    t.remove(files.remove(&id).unwrap().3, id);
                }
                // (nodes that were cut keep their files)
                assert!(files.iter().all(|(id, f)| t.end(f.3) == f.2.len() && t.n(f.3).files.contains(&(f.4, *id))));
                let mut anew = Tree::new();
                let mut order: Vec<_> = files.iter().collect();
                order.sort_by_key(|f| (f.1 .4, f.0));
                order.iter().for_each(|(id, f)| _ = anew.insert(0, 0, &f.2, (f.4, **id)));
                assert_eq!(t.all(0, 0), anew.all(0, 0));
                assert_eq!(t.nodes.len() - t.free.len(), anew.nodes.len());

                let prompt: Vec<u32> = match before.is_empty() || draw(2) == 0 {
                    true => (0..draw(20)).map(|_| draw(kinds) as u32).collect(),
                    false => files.values().next().map_or(Vec::new(), |f| [&f.2[..draw(f.2.len() + 1)], &[draw(kinds) as u32]].concat()),
                };
                let same = |f: &[u32]| f.iter().zip(&prompt).take_while(|(a, b)| a == b).count();
                let most = files.values().map(|f| same(&f.2)).max().unwrap_or(0);
                let last = files.iter().filter(|f| same(&f.1 .2) == most).map(|(id, f)| (f.4, *id)).max();
                let (n, k) = t.find(&prompt);
                assert_eq!((n, t.last(k)), (most, last.map_or(0, |l| l.1)), "{prompt:?}");
                found += (n > 0) as usize;
                inside += (n < t.end(k)) as usize;
                for at in 1..=n {
                    let on = t.on(k, at);
                    assert!(t.end(on) >= at && t.end(on) - t.n(on).ids.len() < at);
                    // a file has these units if it goes through the same node
                    assert!(files.values().all(|f| f.2.len() < at || (t.on(f.3, at) == on) == (f.2[..at] == prompt[..at])));
                }
            }
        }
        assert!(found > 1000 && inside > 200, "{found} {inside}");
    }
}
