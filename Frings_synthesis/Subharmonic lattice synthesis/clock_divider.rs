#[derive(Debug, Clone, Copy)]
pub struct ClockDivider {
    counter: u32,
    divisor: u32,
    state: f32,
}

impl ClockDivider {
    pub const fn new(divisor: u32) -> Self {
        Self {
            counter: 0,
            divisor: if divisor == 0 { 1 } else { divisor },
            state: 1.0,
        }
    }

    #[inline(always)]
    pub fn tick(&mut self, rising_edge: bool) -> f32 {
        if rising_edge {
            self.counter += 1;
            if self.counter >= self.divisor {
                self.counter = 0;
                self.state = -self.state;
            }
        }
        self.state
    }

    pub fn reset(&mut self) {
        self.counter = 0;
        self.state = 1.0;
    }
}