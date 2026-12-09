import { useCallback, useEffect, useRef, useState } from "react";
import VisionPanel from "./VisionPanel.jsx";
import TaskPlanner from "./TaskPlanner.jsx";
import LivePanel from "./LivePanel.jsx";
import GuideEditor from "./GuideEditor.jsx";
import "./workspace.css";

const PROJECTS_KEY="jarvis.prepared-projects.v1";
function savedProjects() {
  try { const value=JSON.parse(localStorage.getItem(PROJECTS_KEY)||"[]");
    return Array.isArray(value) ? value.filter((p) => p.id && p.plan?.steps?.length).slice(0,8) : [];
  } catch { return []; }
}
function storedPlan(plan) {
  const meta={...plan.meta};
  // Persist the compact geometry program, not megabytes of derived render meshes.
  delete meta.reference_build;
  return {...plan,meta};
}

export default function App() {
  const [plan,setPlan]=useState(null);
  const [planRevision,setPlanRevision]=useState(0);
  const [projects,setProjects]=useState(savedProjects);
  const [prompt,setPrompt]=useState("");
  const [planningContext,setPlanningContext]=useState({});
  const [view,setView]=useState("setup");
  const [voice,setVoice]=useState(null);
  const previousProject=useRef(null);
  const receivePlan=useCallback((next) => {
    if (!next || next.needs_clarification) {setPlan(next);return;}
    const id=next.meta?.project_id || crypto.randomUUID();
    const prepared={...next,meta:{...next.meta,project_id:id}};
    previousProject.current=prepared;
    setPlan(prepared);setPlanRevision((n) => n+1);
    setProjects((items) => [{id,title:prepared.title,updatedAt:new Date().toISOString(),plan:storedPlan(prepared)},
      ...items.filter((item) => item.id!==id)].slice(0,8));
    setView("live");
  },[]);
  const reviseActivePlan=useCallback((next) => {
    const id=next.meta?.project_id;
    previousProject.current=next;
    setPlan(next); // keep the live session mounted; this is not a new project
    if (id) setProjects((items) => items.map((item) => item.id===id
      ? {...item,title:next.title,updatedAt:new Date().toISOString(),plan:storedPlan(next)} : item));
  },[]);
  useEffect(() => {
    try {localStorage.setItem(PROJECTS_KEY,JSON.stringify(projects));} catch { /* current project remains usable */ }
  },[projects]);
  useEffect(() => {
    fetch("/api/audio/status").then((r) => r.json()).then(setVoice).catch(() => {});
  },[]);
  function openProject(project) {
    previousProject.current=project.plan;
    setPlan(project.plan);setPrompt(project.plan.meta?.user_prompt || project.title);
    setPlanRevision((n) => n+1);setView("live");
  }
  const prior=previousProject.current;
  const context={...planningContext,constraints:[...(planningContext.constraints||[]),
    ...(prior ? [`Prior project, use only if the new request refers to it: ${prior.title}. Goal: ${prior.goal}.`]:[])]};
  return <div className="workspace-app">
    <header className="workspace-header">
      <a className="workspace-brand" href="/" aria-label="Jarvis home">JARVIS</a>
      <nav aria-label="Workspace">{[["setup","Project"],["live","Live"],["instructions","Steps"]].map(([id,label]) =>
        <button key={id} type="button" aria-current={view===id ? "page" : undefined}
          className={view===id ? "selected" : ""} onClick={() => setView(id)}>{label}</button>)}</nav>
      <span className="workspace-voice-label">{voice?.ready ? "Voice ready" : "Kokoro"}</span>
    </header>
    <main className="workspace-body">
      <TaskPlanner externalPlan={plan} showSetup={view==="setup"} showPlan={view==="instructions"}
        context={context} task={prompt} onPlan={receivePlan} renderFooter={(plannerStatus) => <>
          {view==="live" && <section className="project-reservoir">
            <h2>Prepared projects</h2>
            {projects.length ? <div className="project-cards">{projects.map((project) =>
              <button key={project.id} className="project-card" type="button" onClick={() => openProject(project)}>
                <strong>{project.title}</strong><span>{project.plan.meta?.review_pending ? "Needs connection review" : "Saved guide"} · {project.plan.steps.length} steps</span><span>Open live workspace</span>
              </button>)}</div> : <p>Create a project in the Project tab. Live keeps your prepared projects here.</p>}
            <button className="vp-ghost" type="button" onClick={() => setView("setup")}>Create a project</button>
          </section>}
          {plan && !plan.needs_clarification && <div hidden={view!=="live"}>
            <LivePanel key={`${planRevision}|${plan.meta?.project_id || plan.title}`} plan={plan} onPlanRevision={reviseActivePlan} visible={view==="live"} />
          </div>}
          {view === "instructions" && plan?.steps?.length > 0 && <section className="vp-shell"><GuideEditor guide={plan} onSave={receivePlan}/></section>}
          <footer hidden={view!=="setup"} className="vp-shell workspace-footer">{plannerStatus}</footer>
        </>}>
        {({planTask,planning,checkingPlanner,cancelPlan,savedExamples}) =>
          <VisionPanel onProjectReady={receivePlan} onContextChange={setPlanningContext} constraints={prompt} onPromptChange={setPrompt}
            onPlanTask={planTask} planning={planning} checkingPlanner={checkingPlanner}
            onCancelPlan={cancelPlan} savedExamples={savedExamples} />}
      </TaskPlanner>
    </main>
  </div>;
}
