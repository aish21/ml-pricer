import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { INITIAL_VALUES } from "./formValues";
import { NoteForm } from "./NoteForm";

function renderForm(props: Partial<Parameters<typeof NoteForm>[0]> = {}) {
  const onChange = vi.fn();
  const onUnderlierChange = vi.fn();
  render(
    <NoteForm
      values={INITIAL_VALUES}
      errors={{}}
      spot={731.55}
      underlier="SPY"
      underlierError={null}
      onChange={onChange}
      onUnderlierChange={onUnderlierChange}
      {...props}
    />,
  );
  return { onChange, onUnderlierChange };
}

describe("NoteForm", () => {
  it("groups underliers into ETFs and stocks", async () => {
    const { onUnderlierChange } = renderForm();
    const select = screen.getByRole("combobox", { name: "Underlier" });
    const stocks = within(select).getByRole("group", { name: "Stocks" });
    expect(within(stocks).getByRole("option", { name: "NVDA · NVIDIA" })).toBeInTheDocument();
    expect(within(select).getByRole("group", { name: "ETFs" })).toBeInTheDocument();

    await userEvent.selectOptions(select, "NVDA");
    expect(onUnderlierChange).toHaveBeenCalledWith({ symbol: "NVDA", name: "NVIDIA", type: "equity" });
  });

  it("links a field error to its input", () => {
    renderForm({ errors: { couponRatePct: "Coupon rate must be between 0% and 20%" } });
    const coupon = screen.getByRole("textbox", { name: /Coupon rate/ });
    expect(coupon).toHaveAttribute("aria-invalid", "true");
    expect(coupon).toHaveAccessibleDescription("Coupon rate must be between 0% and 20%");
    expect(screen.getByRole("textbox", { name: /Autocall level/ })).not.toHaveAttribute("aria-invalid");
  });

  it("reports raw text so a field can be cleared", async () => {
    const { onChange } = renderForm();
    await userEvent.clear(screen.getByRole("textbox", { name: /Knock-in level/ }));
    expect(onChange).toHaveBeenLastCalledWith({ ...INITIAL_VALUES, knockInPct: "" });
  });

  it("shows the underlier error beside the control", () => {
    renderForm({ underlierError: "The pricing service is busy; try again in a moment." });
    expect(screen.getByRole("combobox", { name: "Underlier" })).toHaveAccessibleDescription(
      "The pricing service is busy; try again in a moment.",
    );
  });

  it("asks for an accuracy, ±0.002 by default, not a path count", async () => {
    const { onChange } = renderForm();
    const accuracy = screen.getByRole("combobox", { name: "Accuracy" });
    expect(within(accuracy).getAllByRole("option").map((o) => o.textContent)).toEqual([
      "±0.005",
      "±0.002",
      "±0.001",
      "±0.0005",
    ]);
    expect(within(accuracy).getByRole("option", { name: "±0.002" })).toHaveProperty(
      "selected",
      true,
    );
    expect(screen.queryByRole("combobox", { name: "Simulation paths" })).not.toBeInTheDocument();

    await userEvent.selectOptions(accuracy, "±0.0005");
    expect(onChange).toHaveBeenLastCalledWith({ ...INITIAL_VALUES, accuracy: 0.0005 });
  });
});
