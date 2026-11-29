//! Topological DAG walker and Plugin Delay Compensation (PDC) graph aligner.
//!
//! Computes cumulative latency per node in a directed acyclic audio graph, resolves the
//! exact arrival latency at every multi-input merge point, and pre-allocates zero-allocation
//! [`StereoPdcDelayLine`] instances on edges that arrive early so all parallel branches stay
//! sample-accurate and phase-aligned.

use std::fmt;

/// Maximum input slots per node supported by [`GraphLatencyCompensator`].
pub const MAX_PDC_INPUT_SLOTS: usize = 8;

/// Errors returned while configuring or compiling a [`GraphLatencyCompensator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PdcGraphError {
    /// A directed cycle was found; only DAGs can be latency-compensated.
    CycleDetected,
    /// A referenced node index does not exist.
    InvalidNodeIndex(usize),
    /// The configured output node index is invalid.
    InvalidOutputNode(usize),
    /// An input slot exceeded [`MAX_PDC_INPUT_SLOTS`].
    InvalidInputSlot(usize),
    /// A branch compensation delay exceeded the configured safety cap.
    MaxLatencyExceeded { required: usize, max_allowed: usize },
}

impl fmt::Display for PdcGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CycleDetected => write!(f, "cycle detected in audio graph"),
            Self::InvalidNodeIndex(idx) => write!(f, "invalid node index {idx}"),
            Self::InvalidOutputNode(idx) => write!(f, "invalid output node index {idx}"),
            Self::InvalidInputSlot(slot) => write!(f, "invalid input slot {slot}"),
            Self::MaxLatencyExceeded {
                required,
                max_allowed,
            } => write!(f, "required PDC delay {required} exceeds cap {max_allowed}"),
        }
    }
}

impl std::error::Error for PdcGraphError {}

/// Pre-allocated stereo integer-sample delay line for PDC branch alignment.
#[derive(Debug, Clone)]
pub struct StereoPdcDelayLine {
    delay_samples: usize,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    write_idx: usize,
}

impl StereoPdcDelayLine {
    /// Allocate a stereo PDC delay line for `delay_samples`.
    /// When `delay_samples == 0`, no heap buffer is allocated and [`Self::process`] passes through.
    pub fn new(delay_samples: usize) -> Self {
        if delay_samples == 0 {
            Self {
                delay_samples: 0,
                buf_l: Vec::new(),
                buf_r: Vec::new(),
                write_idx: 0,
            }
        } else {
            let len = delay_samples + 1;
            Self {
                delay_samples,
                buf_l: vec![0.0; len],
                buf_r: vec![0.0; len],
                write_idx: 0,
            }
        }
    }

    /// Configured delay in samples.
    #[inline(always)]
    pub fn delay_samples(&self) -> usize {
        self.delay_samples
    }

    /// Clear delay memory to silence.
    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
    }

    /// Process one stereo sample pair through the PDC delay line (zero allocations).
    #[inline(always)]
    pub fn process(&mut self, input: (f32, f32)) -> (f32, f32) {
        let l = if input.0.is_finite() { input.0 } else { 0.0 };
        let r = if input.1.is_finite() { input.1 } else { 0.0 };
        if self.delay_samples == 0 {
            return (l, r);
        }
        let len = self.buf_l.len();
        self.buf_l[self.write_idx] = l;
        self.buf_r[self.write_idx] = r;
        let read_idx = (self.write_idx + len - self.delay_samples) % len;
        let out = (self.buf_l[read_idx], self.buf_r[read_idx]);
        self.write_idx = (self.write_idx + 1) % len;
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GraphEdge {
    source_node: usize,
    dest_node: usize,
    dest_slot: usize,
}

/// Resolved PDC plan for one directed edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdcEdgePlan {
    pub edge_index: usize,
    pub source_node: usize,
    pub dest_node: usize,
    pub dest_slot: usize,
    pub compensation_samples: usize,
}

/// Summary produced by [`GraphLatencyCompensator::compile`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PdcCompilationReport {
    pub topological_order: Vec<usize>,
    pub node_arrival_latencies: Vec<usize>,
    pub node_cumulative_latencies: Vec<usize>,
    pub edge_plans: Vec<PdcEdgePlan>,
    pub total_latency_samples: usize,
}

#[derive(Debug, Clone)]
struct CompiledPdcNode {
    node_idx: usize,
    slot_edges: [Vec<usize>; MAX_PDC_INPUT_SLOTS],
}

/// Topological DAG walker that computes cumulative latencies and aligns parallel branches with PDC.
#[derive(Debug, Clone)]
pub struct GraphLatencyCompensator {
    node_latencies: Vec<usize>,
    edges: Vec<GraphEdge>,
    output_node: Option<usize>,
    max_pdc_samples: usize,

    compiled: bool,
    report: PdcCompilationReport,
    compiled_nodes: Vec<CompiledPdcNode>,
    edge_delays: Vec<StereoPdcDelayLine>,
    node_outputs: Vec<(f32, f32)>,
    slot_scratch: [(f32, f32); MAX_PDC_INPUT_SLOTS],
}

impl Default for GraphLatencyCompensator {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphLatencyCompensator {
    /// Create an empty PDC graph compensator with a default `192_000`-sample cap.
    pub fn new() -> Self {
        Self::with_max_pdc_samples(192_000)
    }

    /// Create an empty PDC graph compensator with an explicit per-edge compensation cap.
    pub fn with_max_pdc_samples(max_pdc_samples: usize) -> Self {
        Self {
            node_latencies: Vec::new(),
            edges: Vec::new(),
            output_node: None,
            max_pdc_samples,
            compiled: false,
            report: PdcCompilationReport::default(),
            compiled_nodes: Vec::new(),
            edge_delays: Vec::new(),
            node_outputs: Vec::new(),
            slot_scratch: [(0.0, 0.0); MAX_PDC_INPUT_SLOTS],
        }
    }

    /// Add a node with intrinsic processing latency `latency_samples`, returning its node index.
    pub fn add_node(&mut self, latency_samples: usize) -> usize {
        let idx = self.node_latencies.len();
        self.node_latencies.push(latency_samples);
        self.compiled = false;
        idx
    }

    /// Update a node's intrinsic latency (marks the graph dirty until [`Self::compile`] is called).
    pub fn set_node_latency(
        &mut self,
        node: usize,
        latency_samples: usize,
    ) -> Result<(), PdcGraphError> {
        let slot = self
            .node_latencies
            .get_mut(node)
            .ok_or(PdcGraphError::InvalidNodeIndex(node))?;
        *slot = latency_samples;
        self.compiled = false;
        Ok(())
    }

    /// Connect `source_node` to `dest_node` at `dest_slot`, returning the edge index.
    pub fn connect(
        &mut self,
        source_node: usize,
        dest_node: usize,
        dest_slot: usize,
    ) -> Result<usize, PdcGraphError> {
        if source_node >= self.node_latencies.len() {
            return Err(PdcGraphError::InvalidNodeIndex(source_node));
        }
        if dest_node >= self.node_latencies.len() {
            return Err(PdcGraphError::InvalidNodeIndex(dest_node));
        }
        if dest_slot >= MAX_PDC_INPUT_SLOTS {
            return Err(PdcGraphError::InvalidInputSlot(dest_slot));
        }
        let edge_idx = self.edges.len();
        self.edges.push(GraphEdge {
            source_node,
            dest_node,
            dest_slot,
        });
        self.compiled = false;
        Ok(edge_idx)
    }

    /// Designate the graph output node.
    pub fn set_output_node(&mut self, node: usize) -> Result<(), PdcGraphError> {
        if node >= self.node_latencies.len() {
            return Err(PdcGraphError::InvalidOutputNode(node));
        }
        self.output_node = Some(node);
        self.compiled = false;
        Ok(())
    }

    /// True if [`Self::compile`] has succeeded since the last topology or latency change.
    #[inline(always)]
    pub fn is_compiled(&self) -> bool {
        self.compiled
    }

    /// Compile the DAG: topological sort, forward DP latency propagation, and PDC delay allocation.
    pub fn compile(&mut self) -> Result<&PdcCompilationReport, PdcGraphError> {
        let count = self.node_latencies.len();
        if let Some(out) = self.output_node {
            if out >= count {
                return Err(PdcGraphError::InvalidOutputNode(out));
            }
        }

        let mut in_degree = vec![0usize; count];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); count];
        for e in &self.edges {
            adj[e.source_node].push(e.dest_node);
            in_degree[e.dest_node] += 1;
        }

        // Deterministic Kahn's topological sort (smallest ready node index first).
        let mut ready: Vec<usize> = in_degree
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| if d == 0 { Some(i) } else { None })
            .collect();
        let mut topo = Vec::with_capacity(count);
        while !ready.is_empty() {
            let node = ready.remove(0);
            topo.push(node);
            for &next in &adj[node] {
                in_degree[next] -= 1;
                if in_degree[next] == 0 {
                    let pos = ready.binary_search(&next).unwrap_or_else(|p| p);
                    ready.insert(pos, next);
                }
            }
        }

        if topo.len() != count {
            self.compiled = false;
            return Err(PdcGraphError::CycleDetected);
        }

        let mut arrival = vec![0usize; count];
        let mut cumulative = vec![0usize; count];
        for &u in &topo {
            let mut max_in = 0usize;
            for e in &self.edges {
                if e.dest_node == u {
                    max_in = max_in.max(cumulative[e.source_node]);
                }
            }
            arrival[u] = max_in;
            cumulative[u] = max_in.saturating_add(self.node_latencies[u]);
        }

        let mut edge_plans = Vec::with_capacity(self.edges.len());
        let mut edge_delays = Vec::with_capacity(self.edges.len());
        for (idx, e) in self.edges.iter().enumerate() {
            let comp = arrival[e.dest_node].saturating_sub(cumulative[e.source_node]);
            if comp > self.max_pdc_samples {
                self.compiled = false;
                return Err(PdcGraphError::MaxLatencyExceeded {
                    required: comp,
                    max_allowed: self.max_pdc_samples,
                });
            }
            edge_plans.push(PdcEdgePlan {
                edge_index: idx,
                source_node: e.source_node,
                dest_node: e.dest_node,
                dest_slot: e.dest_slot,
                compensation_samples: comp,
            });
            edge_delays.push(StereoPdcDelayLine::new(comp));
        }

        let mut compiled_nodes = Vec::with_capacity(count);
        for &node_idx in &topo {
            let mut slot_edges: [Vec<usize>; MAX_PDC_INPUT_SLOTS] = Default::default();
            for (edge_idx, e) in self.edges.iter().enumerate() {
                if e.dest_node == node_idx {
                    slot_edges[e.dest_slot].push(edge_idx);
                }
            }
            compiled_nodes.push(CompiledPdcNode {
                node_idx,
                slot_edges,
            });
        }

        let total_latency = match self.output_node {
            Some(out) => cumulative[out],
            None => cumulative.iter().copied().max().unwrap_or(0),
        };

        self.report = PdcCompilationReport {
            topological_order: topo,
            node_arrival_latencies: arrival,
            node_cumulative_latencies: cumulative,
            edge_plans,
            total_latency_samples: total_latency,
        };
        self.compiled_nodes = compiled_nodes;
        self.edge_delays = edge_delays;
        self.node_outputs.resize(count, (0.0, 0.0));
        self.node_outputs.fill((0.0, 0.0));
        self.compiled = true;
        Ok(&self.report)
    }

    /// Total graph latency in samples at the output node (or max sink if unset).
    #[inline(always)]
    pub fn total_latency_samples(&self) -> usize {
        self.report.total_latency_samples
    }

    /// Cumulative latency of `node` in samples, if valid and compiled.
    pub fn node_cumulative_latency(&self, node: usize) -> Option<usize> {
        self.report.node_cumulative_latencies.get(node).copied()
    }

    /// Allocated PDC compensation delay for `edge_index` in samples.
    pub fn edge_compensation_samples(&self, edge_index: usize) -> Option<usize> {
        self.edge_delays.get(edge_index).map(StereoPdcDelayLine::delay_samples)
    }

    /// Compiled topological execution order.
    pub fn topological_order(&self) -> &[usize] {
        &self.report.topological_order
    }

    /// Full compilation report.
    pub fn report(&self) -> &PdcCompilationReport {
        &self.report
    }

    /// Reset all PDC delay lines and cached node outputs without deallocating.
    pub fn reset(&mut self) {
        for d in &mut self.edge_delays {
            d.reset();
        }
        self.node_outputs.fill((0.0, 0.0));
        self.slot_scratch = [(0.0, 0.0); MAX_PDC_INPUT_SLOTS];
    }

    /// Execute one stereo frame across the compiled DAG with zero heap allocations.
    ///
    /// `eval_node(node_idx, slot_inputs, graph_input)` evaluates node `node_idx` given its
    /// latency-aligned input slots `&[(f32, f32)]` and returns its stereo output.
    #[inline]
    pub fn process_frame<F>(&mut self, input: (f32, f32), mut eval_node: F) -> (f32, f32)
    where
        F: FnMut(usize, &[(f32, f32)], (f32, f32)) -> (f32, f32),
    {
        let clean_in = (
            if input.0.is_finite() { input.0 } else { 0.0 },
            if input.1.is_finite() { input.1 } else { 0.0 },
        );
        if !self.compiled || self.compiled_nodes.is_empty() {
            return clean_in;
        }

        for compiled in &self.compiled_nodes {
            let node_idx = compiled.node_idx;
            for slot in 0..MAX_PDC_INPUT_SLOTS {
                let mut sum_l = 0.0f32;
                let mut sum_r = 0.0f32;
                for &edge_idx in &compiled.slot_edges[slot] {
                    let src_idx = self.edges[edge_idx].source_node;
                    let src_out = self.node_outputs[src_idx];
                    let (dl, dr) = self.edge_delays[edge_idx].process(src_out);
                    sum_l += dl;
                    sum_r += dr;
                }
                self.slot_scratch[slot] = (sum_l, sum_r);
            }

            let out = eval_node(node_idx, &self.slot_scratch, clean_in);
            self.node_outputs[node_idx] = (
                if out.0.is_finite() { out.0 } else { 0.0 },
                if out.1.is_finite() { out.1 } else { 0.0 },
            );
        }

        match self.output_node {
            Some(idx) => self.node_outputs[idx],
            None => (0.0, 0.0),
        }
    }

    /// Process a stereo block in-place across the compiled DAG with zero allocations.
    pub fn process_block<F>(&mut self, left: &mut [f32], right: &mut [f32], mut eval_node: F)
    where
        F: FnMut(usize, &[(f32, f32)], (f32, f32)) -> (f32, f32),
    {
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let (ol, or) = self.process_frame((*l, *r), &mut eval_node);
            *l = ol;
            *r = or;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diamond_dag_aligns_parallel_branches_exactly() {
        let mut graph = GraphLatencyCompensator::new();
        let input = graph.add_node(0);
        let slow = graph.add_node(64);
        let fast = graph.add_node(0);
        let sum = graph.add_node(0);

        graph.connect(input, slow, 0).unwrap();
        graph.connect(input, fast, 0).unwrap();
        let e_slow = graph.connect(slow, sum, 0).unwrap();
        let e_fast = graph.connect(fast, sum, 1).unwrap();
        graph.set_output_node(sum).unwrap();
        graph.compile().unwrap();

        assert_eq!(graph.total_latency_samples(), 64);
        assert_eq!(graph.edge_compensation_samples(e_slow), Some(0));
        assert_eq!(graph.edge_compensation_samples(e_fast), Some(64));

        let mut slow_delay = StereoPdcDelayLine::new(64);
        let mut impulse_hits = 0usize;
        for t in 0..160 {
            let x = if t == 0 { 1.0 } else { 0.0 };
            let (ol, _) = graph.process_frame((x, x), |node, slots, g_in| match node {
                0 => g_in,
                1 => slow_delay.process(slots[0]),
                2 => slots[0],
                3 => (slots[0].0 + slots[1].0, slots[0].1 + slots[1].1),
                _ => (0.0, 0.0),
            });
            if ol.abs() > 0.5 {
                assert_eq!(t, 64, "misaligned impulse at t={t}");
                assert!((ol - 2.0).abs() < 1e-6, "expected 2.0 sum, got {ol}");
                impulse_hits += 1;
            }
        }
        assert_eq!(impulse_hits, 1);
    }

    #[test]
    fn cycle_is_rejected_without_panicking() {
        let mut graph = GraphLatencyCompensator::new();
        let a = graph.add_node(0);
        let b = graph.add_node(0);
        graph.connect(a, b, 0).unwrap();
        graph.connect(b, a, 0).unwrap();
        assert_eq!(graph.compile(), Err(PdcGraphError::CycleDetected));
    }

    #[test]
    fn dynamic_recompilation_and_nan_safety() {
        let mut graph = GraphLatencyCompensator::new();
        let a = graph.add_node(10);
        let b = graph.add_node(30);
        let c = graph.add_node(0);
        let e_ac = graph.connect(a, c, 0).unwrap();
        graph.connect(b, c, 1).unwrap();
        graph.set_output_node(c).unwrap();
        graph.compile().unwrap();
        assert_eq!(graph.edge_compensation_samples(e_ac), Some(20));

        graph.set_node_latency(a, 45).unwrap();
        assert!(!graph.is_compiled());
        graph.compile().unwrap();
        assert_eq!(graph.total_latency_samples(), 45);
        assert_eq!(graph.edge_compensation_samples(e_ac), Some(0));

        let (l, r) = graph.process_frame((f32::NAN, f32::INFINITY), |_, _, g| g);
        assert!(l.is_finite() && r.is_finite());
    }

    #[test]
    fn randomized_dag_paths_have_equal_total_delay() {
        let mut seed = 0x1234_5678u64;
        let mut next_u = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize
        };

        for _ in 0..20 {
            let mut graph = GraphLatencyCompensator::new();
            let n = 8;
            for _ in 0..n {
                graph.add_node(next_u() % 50);
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    if next_u() % 2 == 0 {
                        let slot = next_u() % MAX_PDC_INPUT_SLOTS;
                        let _ = graph.connect(i, j, slot);
                    }
                }
            }
            let report = graph.compile().unwrap().clone();
            for plan in &report.edge_plans {
                let arrival = report.node_arrival_latencies[plan.dest_node];
                let src_cum = report.node_cumulative_latencies[plan.source_node];
                assert_eq!(src_cum + plan.compensation_samples, arrival);
            }
        }
    }
}
