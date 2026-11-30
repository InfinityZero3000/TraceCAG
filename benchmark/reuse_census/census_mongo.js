// RQ1: repeated Lexi questions per learner (aggregates only, never message text).
// Pass the test-account ids to exclude as EXCLUDE (comma separated user ids).
const d = db.getSiblingDB(process.env.DBN || "lexilingo");
const exclude = new Set((process.env.EXCLUDE || "").split(",").filter(Boolean));
const norm = s => (s || "").toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, " ").replace(/\s+/g, " ").trim();
const msgs = d.lexi_messages.find({ role: "user" }, { content: 1, user_id: 1, session_id: 1, timestamp: 1 }).sort({ timestamp: 1 }).toArray();
const perUser = {}, global = {};
let total = 0, selfRepeat = 0, otherUser = 0; const users = new Set();
for (const m of msgs) {
  if (exclude.has(String(m.user_id))) continue;
  const q = norm(m.content); if (!q) continue;
  total++; users.add(String(m.user_id));
  const ku = m.user_id + "|" + q;
  if (perUser[ku]) selfRepeat++; else if (global[q]) otherUser++;
  perUser[ku] = 1; global[q] = 1;
}
print(JSON.stringify({ lexi_user_messages: total, learners: users.size, repeat_same_learner: selfRepeat, repeat_other_learner_only: otherUser }));
print(JSON.stringify(d.learner_observation_spool.aggregate([
  { $group: { _id: { ns: { $arrayElemAt: [{ $split: ["$concept_id", ":"] }, 0] }, status: "$status" }, n: { $sum: 1 } } }
]).toArray()));
