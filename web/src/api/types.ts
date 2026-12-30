import type { components } from "./schema";

type Schemas = components["schemas"];

export type ContractInput = Schemas["PhoenixContractRequest"];
export type MarketInput = Schemas["EquityMarketTermStructureRequest"];
export type MarketEcho = Schemas["MarketEcho"];
export type PriceResult = Schemas["PriceResult"];
export type Diagnostics = Schemas["Diagnostics"];
export type RiskResult = Schemas["RiskResult"];
export type Sensitivities = RiskResult["sensitivities"];
export type Sensitivity = Schemas["Sensitivity"];

export type PriceRequest = Schemas["PhoenixPricingRequest"];
export type DiagnosticsRequest = Schemas["PhoenixDiagnosticsRequest"];
export type RiskRequest = Schemas["PhoenixRiskRequest"];
export type ResearchMarketRequest = Schemas["ResearchTermStructureBuildRequest"];
export type UnderlierType = ResearchMarketRequest["market"]["underlier_type"];

export type WorstOfRequest = Schemas["WorstOfPricingRequest"];
export type WorstOfResult = Schemas["WorstOfResult"];
export type BasketMarket = Schemas["BasketMarket"];
