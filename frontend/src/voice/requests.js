// Shared by voice playback so requests for detail are not clipped as short replies.
export function wantsDetail(text) {
  return /\b(?:explain|elaborat(?:e|ion)|(?:in|more) detail|why|walk me through|talk me through|tell me more|break (?:it|that|this|the step) down|be more specific|more clearly|i(?:'m| am) confused|i (?:don.t|do not) understand)\b/i.test(text || "");
}
