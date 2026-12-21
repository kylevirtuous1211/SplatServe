// The scan game (G50, opt-in at join): the meter is S2Tok's scene memory fill, tokens / max_tokens from the header
// of each update the viewer shows. The wave fires once, until Clear, at the first shown update where the memory is
// full, or at least half full with the last WINDOW shown updates adding under STALL of its tokens; it is the rule
// experiments/coverage-game/g50.py (fires) measured.
const WINDOW = 10, STALL = 0.02, HALF = 0.5;

export class ScanGame {
    private history: number[] = [];
    fired = false;

    reset() {
        this.history = [];
        this.fired = false;
    }

    /** One shown update's memory; true exactly once, at the update the wave is shown for. */
    shown(tokens: number, max: number): boolean {
        this.history.push(tokens);
        if (this.history.length > WINDOW + 1) this.history.shift();
        if (this.fired) return false;
        const stalled = tokens >= HALF * max && this.history.length > WINDOW && tokens - this.history[0] < STALL * tokens;
        this.fired = tokens >= max || stalled;
        return this.fired;
    }
}
