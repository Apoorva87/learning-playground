// One scene shared by every chapter. Prose that quotes these values should agree with them.
// Units: centimeters and seconds. Every value below is a teaching assumption unless a run record says otherwise.
window.physicalScene = {
  arm: {
    links: [8, 8],                 // shoulder-to-elbow and elbow-to-gripper, cm
    reach: 16,
    note: 'Top view of a two-joint planar arm. q₁ turns the first link from the base x axis; q₂ turns the second link relative to the first.'
  },
  // Base frame: origin at the shoulder, top view.
  base: {
    pickup: [12, -6],
    tray: [12, 6],
    // A low fixture: the arm's links pass above it, but the held block must go around it.
    // That opens the far lane (carry-frame y < 0), the detour every chapter draws.
    fixture: { center: [12, 0], radius: 1.5, low: true }
  },
  // Carry frame: origin at the pickup point, x toward the tray (base +y), y toward the shoulder (base −x).
  carry: {
    pickup: [0, 0],
    tray: [12, 0],
    fixture: { center: [6, 0], radius: 1.5 },
    toBase: ([x, y]) => [12 - y, x - 6]
  },
  rates: {
    servoHz: 1000,               // joint loop
    cameraHz: 30,
    decisionPeriod: 0.1,         // one policy decision (one "tick") every 100 ms
    nominalStep: 2,              // cm per tick at 20 cm/s
    speed: 20                    // cm/s along the carry
  },
  // t = 0 is the start of the carry, with the block lifted at the pickup point.
  acts: [
    { id: 'before', title: 'Before the carry', span: 't < 0' },
    { id: 'during', title: 'During the carry', span: 't ≥ 0 until release' },
    { id: 'after', title: 'After the carry', span: 'after release' }
  ]
};
