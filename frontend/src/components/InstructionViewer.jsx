import { useState } from "react";

export default function InstructionViewer({ build }) {
  const [currentStep, setCurrentStep] = useState(0);

  const steps = build.steps;
  const step = steps[currentStep];

  return (
    <section>
      <h2>{build.name}</h2>

      <p>
        Step {currentStep + 1} of {steps.length}
      </p>

      <h3>{step.instruction}</h3>

      <h4>Parts needed:</h4>
      <ul>
        {step.adds.map((piece, index) => (
          <li key={index}>
            {piece.color} {piece.piece_type}
          </li>
        ))}
      </ul>

      <button
        onClick={() => setCurrentStep(currentStep - 1)}
        disabled={currentStep === 0}
      >
        Previous
      </button>

      <button
        onClick={() => setCurrentStep(currentStep + 1)}
        disabled={currentStep === steps.length - 1}
      >
        Next
      </button>
    </section>
  );
}