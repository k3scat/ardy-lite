import type { Segment } from "./api";

const one = (text: string, seconds = 4): Segment[] => [{ text, frames: seconds * 30 }];
const then = (...parts: [string, number][]): Segment[] => parts.map(([text, s]) => ({ text, frames: s * 30 }));

export const GROUPS: { name: string; items: Segment[][] }[] = [
  {
    name: "Gestures",
    items: [
      "Someone waves hello.",
      "A person bows politely.",
      "Someone shrugs their shoulders.",
      "A soldier salutes.",
      "Someone points straight ahead with the right hand.",
      "Someone folds their arms and waits impatiently.",
      "Someone hides their eyes behind their hands.",
      "She twirls twice like a ballerina and curtsies.",
      "A bodybuilder shows off his muscles.",
    ].map((t) => one(t)),
  },
  {
    name: "Moving",
    items: [
      "Someone strolls along, relaxed.",
      "Someone hurries along with quick, short steps.",
      "A fashion model struts down the runway.",
      "Someone steps back carefully, twice.",
      "A person sneaks forward carefully.",
      "A person limps on an injured right leg.",
      "A person jumps up and down three times.",
      "A person walks in a circle to the left.",
    ].map((t) => one(t, 6)),
  },
  {
    name: "Dance and sport",
    items: [
      "A person is doing a hip hop dance while moving around.",
      "A couple dancer steps to a salsa beat.",
      "A person dances around with joy.",
      "A boxer throws a jab, a cross and finishes with an uppercut.",
      "A golfer lines up a putt and taps the ball.",
      "A person does a cartwheel.",
    ].map((t) => one(t, 6)),
  },
  {
    name: "Sitting and lying",
    items: [
      "Someone takes a seat on a bench.",
      "A person lowers themselves to the ground and sits.",
      "A knight drops to one knee.",
      "Someone wakes up on the floor and gets to their feet.",
      "A tired old woman slowly lowers herself into a chair.",
    ].map((t) => one(t, 6)),
  },
  {
    name: "Changing prompts",
    items: [
      then(["A person walks forward.", 3], ["A person stops and waves with the right hand.", 3], ["A person bows politely.", 3]),
      then(["A person stands idle.", 2], ["A person jumps in surprise.", 2], ["A person runs away.", 3]),
      then(["A person dances around with joy.", 4], ["A person lowers themselves to the ground and sits.", 4]),
      then(["A person walks forward.", 3], ["A person turns around to the left.", 2], ["A person walks forward.", 3]),
    ],
  },
];

export const ALL = GROUPS.flatMap((g) => g.items);
