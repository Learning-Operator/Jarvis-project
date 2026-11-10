// Colour names the model or a build file might use -> something we can paint with.
export const PAINT = {
  red: "#d8433b", orange: "#e8742a", yellow: "#f2cb32", green: "#3aa655", lime: "#9ccc3c",
  blue: "#2f66c8", light_blue: "#6fb6e6", dark_blue: "#1f3f86", purple: "#7a4bb0", pink: "#e67aa6",
  white: "#f4f4ee", black: "#262626", gray: "#9a9a9a", grey: "#9a9a9a", light_gray: "#b9bcbc",
  dark_gray: "#5b5f62", light_bluish_gray: "#a3a8ab", dark_bluish_gray: "#5f666b", brown: "#7a4e2d",
  reddish_brown: "#6e3a26", tan: "#d9c08c", beige: "#d9c08c", cream: "#ecdca8",
  transparent: "#cfe6ee", clear: "#cfe6ee",
};
export const paintOf = (name) => PAINT[name] || null;
export const pretty = (kind) => String(kind).replace(/_/g, " ");
