import { Component, type ReactNode } from "react";
import { PanelError } from "../PanelStatus/PanelStatus";

const MESSAGE = "This view could not be loaded. Reload the page to try again.";

interface ViewBoundaryProps {
  /** The view's reserved height, which the error keeps. */
  height: number;
  children: ReactNode;
}

/**
 * Contains a failed lazy view (a chunk that cannot be fetched, say after a
 * redeploy) to its panel, so the price and the form stay usable. React.lazy
 * keeps the rejection, so only a reload can bring the view back.
 */
export class ViewBoundary extends Component<ViewBoundaryProps, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (this.state.failed) return <PanelError message={MESSAGE} height={this.props.height} />;
    return this.props.children;
  }
}
