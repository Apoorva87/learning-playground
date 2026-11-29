// Opening a topic reveals one concrete question, its interfaces and room to steer.
const courseSections = {
  body: {
    study: 'Move one joint. Which measurements change even if the camera loses sight of the block?',
    handoff: 'Joint angles, image pixels and timestamps become observations. Kinematics relates joint angles to the pose of the gripper.',
    source: ['MIT · Basic Pick and Place','https://manipulation.mit.edu/pick.html']
  },
  state: {
    study: 'Point to a pixel on the block, then locate the same point relative to the robot base. What happens if the camera tilts?',
    handoff: 'A calibrated camera plus a geometric assumption or a depth reading can turn a pixel into a position. A tracker can carry an uncertain estimate between frames.',
    source: ['MIT · Output Feedback','https://underactuated.mit.edu/output_feedback.html']
  },
  world: {
    study: 'Imagine two pushes on the same block. Which predicted future puts it closer to the tray? Which assumption fails if the block slips?',
    handoff: 'A dynamics model takes a state and an action and predicts a future state. Learned world models can also predict in a compressed representation. Dreamer trains behavior using imagined futures.',
    source: ['DreamerV3 · Research project','https://danijar.com/project/dreamerv3/']
  },
  policy: {
    study: 'Follow one image and the words “blue block” through OpenVLA. Then compare how Diffusion Policy refines a sequence of actions from noise.',
    handoff: 'Original OpenVLA predicts action tokens from an image and an instruction. The Diffusion Policy Lift example uses camera images and robot measurements to condition a sequence of continuous actions.',
    source: ['OpenVLA · Model architecture','https://openvla.github.io/'],
    extra: ['Diffusion Policy · Visuomotor learning','https://diffusion-policy.cs.columbia.edu/']
  },
  planning: {
    study: 'The gripper can reach the tray directly, but a tall object blocks the path. Where would you add a waypoint?',
    handoff: 'Task planning orders reach, grasp, transport and release. Motion planning finds a feasible route between poses. A controller follows the resulting targets.',
    source: ['MIT · Feedback Motion Planning','https://underactuated.mit.edu/feedback_motion_planning.html']
  },
  control: {
    study: 'Disturb the arm halfway to the tray. Predict the endpoint before you switch feedback on.',
    handoff: 'A policy might set a gripper target once per image while a servo repeatedly reads joint sensors and adjusts commands between images. Delayed observations change the correction.',
    source: ['MIT · Output Feedback','https://underactuated.mit.edu/output_feedback.html']
  },
  training: {
    study: 'Inspect one demonstration as a sequence of observations and actions. What variation would help a policy learn to handle a tray in a new position?',
    handoff: 'Imitation learning fits demonstrated actions. Reinforcement learning uses rewards from rollouts. Simulation can supply varied scenes, while real trajectories capture the behavior of actual hardware.',
    source: ['Open X-Embodiment · Robot trajectories','https://robotics-transformer-x.github.io/'],
    extra: ['MIT · Imitation Learning','https://underactuated.mit.edu/imitation.html']
  },
  evaluation: {
    study: 'A reach succeeds on an empty table. Change lighting, add clutter, or delay one observation. Which failure would an average success rate hide?',
    handoff: 'Track task completion, intervention and failure type across held-out cases. Compare simulated outcomes with hardware observations. At runtime, independent limits can stop an unsafe motion.',
    source: ['SIMPLER · Paired simulation and real-world evaluations','https://simpler-env.github.io/']
  }
};
const sectionTitles = {general:'Whole course'};
function element(tag, text, className) {
  const item = document.createElement(tag);
  if (text) item.textContent = text;
  if (className) item.className = className;
  return item;
}
for (const article of document.querySelectorAll('#outline article')) {
  const id = article.id, data = courseSections[id];
  sectionTitles[id] = article.querySelector('h3').textContent;
  const details = element('details', '', 'topic');
  details.id = id;
  const summary = element('summary'), title = element('div');
  title.append(article.querySelector('h3'));
  const tag = element('span','','choice-tag');tag.id = 'tag-'+id;title.append(tag);
  summary.append(title,article.querySelector('p'));
  const panel = element('div','','topic-content'), lesson = element('div');
  lesson.append(element('h4','A question to explore'),element('p',data.study),element('p',data.handoff));
  const refs = element('p','','meta');
  for (const [label, url] of [data.source,data.extra].filter(Boolean)) {
    if (refs.firstChild) refs.append(' · ');
    const link = element('a',label);link.href=url;refs.append(link);
  }
  lesson.append(refs);
  const moduleLink = document.querySelector('#reading-list a[data-section="'+id+'"]');
  if (moduleLink) {
    const entry = moduleLink.cloneNode(true);
    entry.className = 'lesson-entry';
    entry.textContent = 'Read the lesson · ' + moduleLink.textContent;
    lesson.append(entry);
  }
  const feedback = element('div');
  feedback.id = 'notes-'+id;
  panel.append(lesson,feedback);
  details.append(summary,panel);article.replaceWith(details);
}
function revealAnchor() {
  const target = document.getElementById(location.hash.slice(1));
  if (target?.matches('details.topic')) target.open = true;
}
revealAnchor();window.addEventListener('hashchange',revealAnchor);

// Compare source snapshots so rendered diagrams never count as course edits.
const courseSnapshots = new Map(['#milestones','#coursework'].map(selector=>[selector,document.querySelector(selector).innerHTML]));
async function refreshCourse() {
  if (location.protocol === 'file:' || document.hidden) return;
  try {
    const response = await fetch('index.html',{cache:'no-store'});
    if (!response.ok) return;
    const latest = new DOMParser().parseFromString(await response.text(),'text/html');
    for (const selector of ['#milestones','#coursework']) {
      const before = document.querySelector(selector), after = latest.querySelector(selector);
      if (after && courseSnapshots.get(selector)!==after.innerHTML) {
        courseSnapshots.set(selector,after.innerHTML);
        before.replaceChildren(...after.childNodes);
      }
    }
  } catch { /* Keep the last published course state visible while offline. */ }
}
setInterval(refreshCourse,15000);
window.addEventListener('focus',refreshCourse);
