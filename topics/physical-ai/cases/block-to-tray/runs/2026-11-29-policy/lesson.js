// Teachable Code reads RUN.probe from runs.json. The clean source checkout supplies the cited Python.
const implementation = "prismatic/models/vlas/openvla.py";
const decoder = "prismatic/vla/action_tokenizer.py";
const sample = RUN.probe.samples[0];
const parts = [
  ["observe", "Observation", "Image and instruction", implementation],
  ["generate", "Generate", "One token per coordinate", implementation],
  ["decode", "Decode", "Token to normalized value", decoder],
  ["scale", "Rescale", "Value in the robot's units", implementation]
];
const edges = parts.slice(1).map((part, i) => [parts[i][0], part[0]]);
function step(i, title, plain, input, transform, output, lines, proof, ask) {
  const [id, name, sub, file] = parts[i];
  const value = ([text, prov]) => ({type:"text", label:sub, text, prov});
  return {
    id, chapter:"OpenVLA's action interface", title, plain, cap:title,
    show:i === 0 ? parts.map(part => part[0]) : [], focus:[id],
    flow:i ? [{from:parts[i-1][0], to:id, label:name}] : [],
    input:value(input), transform:{label:name, text:transform}, output:value(output),
    log:[i ? parts[i-1][1] : "Robot", name, title, ""],
    code:{f:file, a:lines[0], b:lines[1], must:proof}, ask
  };
}
LESSON = {
  id:"physical-ai-openvla-interface", kind:"library", title:"OpenVLA · Follow one action coordinate",
  question:"How does a camera image and an instruction become a command the robot can use?",
  repo:{name:"OpenVLA", url:"https://github.com/openvla/openvla", commit:RUN.probe.revision},
  limits:[
    "The token-decoding method ran on supplied IDs using a 32,000-entry vocabulary size. The camera, instruction and centimetre ranges are teaching examples. Model inference and physical motion were outside this trial."
  ],
  stage:{mode:"2d", world:{w:875,h:475}, edges, legend:[["Policy interface","--tf"]],
    objects:Object.fromEntries(parts.map(([id,label,sub,file],i) => [id,{
      label,sub,x:[55,470,470,55][i],y:[65,65,295,295][i],w:275,h:100,
      type:"node",role:i === 1 ? "model" : "data",files:[file]
    }]))},
  steps:[
    step(0,"Read the image and the goal",
      "A camera can show both the blue block and a tray. The instruction names what the user wants. The original OpenVLA prediction method accepts one image and a string. The controller can keep its own measurements.",
      ["Camera frame + ‘put the blue block in the tray’","illustrative"],"Accept image and instruction.",
      ["The method builds a prompt and prepares image pixels.","read"],[35,46],"image: Image, instruction: str"),
    step(1,"Generate the coordinates of one action",
      "The model uses image features and the instruction to choose action tokens in sequence. In a seven-coordinate setup, those seven tokens describe a single control step. The first token can represent horizontal tool displacement.",
      ["Prompt token IDs and image pixels","read"],"Generate one token for each action dimension.",
      ["A sequence of action-token IDs","read"],[81,86],"max_new_tokens=self.get_action_dim"),
    step(2,"Decode a supplied token",
      "We supplied token 31808 to the published decoder. A token indexes a bin of normalized values. The method looks up the center of that bin. The input token was chosen for this exercise.",
      [String(sample.token),"illustrative"],"Look up the bin center.",
      [sample.normalized.toFixed(6) + " in normalized units","ran"],[65,68],"return self.bin_centers",
      {q:"What else do you need to turn this normalized x value into centimetres?", options:["The action scale for this robot and dataset","The camera's pixel count"],answer:0,explain:"The x coordinate has to be scaled to the action range of the robot data."}),
    step(3,"Restore the units for the robot",
      "OpenVLA looks up action statistics for the chosen dataset. The probe used an illustrative x range from −2 cm to +2 cm. For a 10 cm starting position, the decoded token would take the target to roughly 11 cm.",
      [sample.normalized.toFixed(6),"ran"],"Scale with the first and 99th percentiles for x.",
      ["Example displacement " + sample.delta_cm.toFixed(6) + " cm","ran"],[93,101],"0.5 * (normalized_actions + 1)")
  ]
};
