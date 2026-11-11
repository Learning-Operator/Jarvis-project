import BuildViewer from "./BuildViewer.jsx";
import BoardViewer from "./BoardViewer.jsx";
import SolidViewer from "./SolidViewer.jsx";
import GeneralViewer from "./GeneralViewer.jsx";

// One place that picks how a build is drawn, by its domain. A new domain adds one line here.
const VIEWERS = { breadboard: BoardViewer, anything: GeneralViewer, objects3d: SolidViewer };

export default function Viewer(props) {
  const Pick = VIEWERS[props.build?.domain] || BuildViewer;
  return <Pick {...props} />;
}
