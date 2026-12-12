"""The historical-only GWI: for each year, the values from the regression
that ended in that year. For combine_results_iterations.py.
"""
import src.postprocessing.results_layout as results_layout


def map_definition_to_label(
        definition=None, year=None, label=None, invert=False):
    """A definition's label for a year, as the headlines CSV writes it
    (e.g. AR6 in 2025: '2016-2025'); or, with invert, the definition a
    label belongs to."""

    if not invert:
        mapping = {
            'ANNUAL': str(year),
            'SR15': f'{year} (SR15 definition)',
            'AR6': f'{year-9}-{year}',
            'CGWL': f'{year-9}-{year+9} (CGWL definition)',
            'RATES': f'{year-9}-{year} (AR6 rate definition)',
        }

        return mapping.get(definition, None)

    elif invert:
        if 'rate' in label:
            return 'RATES'
        elif 'CGWL' in label:
            return 'CGWL'
        elif 'SR15' in label:
            return 'SR15'
        # Check whether label is of the form 'YYYY-YYYY'
        elif '-' in label and label.replace('-', '').isdigit():
            return 'AR6'
        else:
            return 'ANNUAL'


def get_available_definitions(results_dfs, scen, ens, reg_vars,
                              reg_ranges_all):
    """Determine the definitions available in the headlines.

    Note this doesn't work out all the years that each definition is
    available for; we just need to know which definitions are available for
    any regression range for this configuration; the actual years will be
    handled later in combine_historical_only, which handles gaps in the data
    on a case by case basis.
    """
    # The definitions any range's headlines have
    available_definitions = set()

    for reg_range in reg_ranges_all:
        if 'headlines' not in results_dfs[scen][ens][reg_vars][reg_range]:
            continue
        else:  # we do have a headlines file
            df = results_dfs[scen][ens][reg_vars][reg_range]['headlines']
            for label in df.index:
                available_definitions.add(
                    map_definition_to_label(
                        label=label, invert=True)
                )

    # Check if available_definitions is empty:
    if not available_definitions:
        valid_definitions = ['ANNUAL']
        from_headlines = False
    else:
        valid_definitions = list(available_definitions)
        from_headlines = True

    print('      Valid definitions: ',  valid_definitions)
    return valid_definitions, from_headlines


def calculate_historical_only(
    results_dfs
):
    """Derive the historical-only datasets and save them as CSVs.

    For every scenario, selection and set of regressed variables with more
    than one regressed range, and for each definition available (ANNUAL, AR6,
    SR15, CGWL), builds a timeseries in which each year's value comes from
    the regression that ends in that year, and writes it to
    AGGREGATED_FOLDER (combine_historical_only). Plots nothing.

    In the pipeline: step 4 of the script, run with --re-calculate=y. Step 5,
    load_historical_only_dfs, reads the CSVs back for plotting.
    """

    print('\nGenerating historical-only timeseries')
    for scen in sorted(results_dfs.keys()):
        print('INPUTS:', scen)

        for ens in results_dfs[scen].keys():
            print('  ENSEMBLE-MEMBER:', ens)

            for reg_vars in sorted(results_dfs[scen][ens].keys()):
                print('    REGRESSED-VARIABLES:', reg_vars)

                # Get all available regressed year ranges
                reg_ranges_all = sorted(
                    list(results_dfs[scen][ens][reg_vars].keys()))

                if len(reg_ranges_all) == 1:
                    # No historical years to compare against, so skip to the
                    # next set of variables.
                    print('      Only one regressed range available; ' +
                          'skipping historical-only calculation.')
                    continue

                # The +PRE variant also includes the years before the
                # earliest regressed range, but with the same definitions as
                # the historical-only dataset. This is
                # inconsistent with the way the historical-only dataset is
                # calculated, but is included as a reference for plotting.
                # If I really want a full-information (instead of
                # historical-only) dataset using the various definitions, this
                # will need doing inside GWI.py (and could easily be added
                # using a new argv of 'all' alongside 'y' and 'n').

                # Determine which definitions to calculate the
                # historical-only timeseries for.

                definitions, from_headlines = get_available_definitions(
                    results_dfs, scen, ens, reg_vars, reg_ranges_all)

                print(f'      Available definitions: {definitions}')
                print(f'      Using headlines dataframe: {from_headlines}')

                # Determine whether to pull each definition from the headlines
                # or timeseries dataframe. You can only pull annual years from
                # the both headlines and timeseries dataframes. The value of
                # selecting, is that the headlines are much more
                # computationally expensive to calculate, do you may not always
                # calculate the headlines for all regressed_year ranges.

                for definition in definitions:
                    combine_historical_only(
                        scen, ens, reg_vars, reg_ranges_all,
                        definition, from_headlines,
                        results_dfs)


def combine_historical_only(scen, ens, reg_vars, reg_ranges_all,
                            definition, from_headlines, results_dfs):
    """Calculate historical-only timeseries for each definition."""

    # Identift range of regressed years
    min_regressed_range = min(reg_ranges_all)
    max_regressed_range = max(reg_ranges_all)

    print('      Creating historical-only timeseries for '
          f'{definition}: between ' +
          f'{min_regressed_range} and {max_regressed_range}')

    # Prepare empty timeseries for each definition
    df_hist = results_dfs[
        scen][ens][reg_vars][reg_ranges_all[0]]['timeseries'].copy()
    df_hist[:] = 0

    # Collect the appropriate regressed range results
    for reg_range in reg_ranges_all:
        # Extract the relevant definition names for this regressed range
        current_year = int(reg_range.split('-')[1])
        label = map_definition_to_label(definition, current_year)

        # Select the type of dataset to pull the results from.
        res_type = 'headlines' if from_headlines else 'timeseries'

        # Check availability of this definition time for this configuration
        if label in results_dfs[scen
                                         ][ens
                                           ][reg_vars
                                             ][reg_range
                                               ][res_type
                                                 ].index:
            # Pull out the relevant definition/time data
            _df = results_dfs[scen
                              ][ens
                                ][reg_vars
                                  ][reg_range
                                    ][res_type
                                      ].loc[label]
            df_hist.loc[current_year] = _df

        else:
            pass  # definition not available for this regressed range

    # Remove all years that are not the end of an attribution
    # period to avoid confusion (i.e. the longer earlier years
    # before the historical-only focus period).
    end_years = [int(reg_range.split('-')[1])
                 for reg_range in reg_ranges_all]
    smallest_end_year = min(end_years)
    largest_end_year = max(end_years)

    # Filter the dataframe to only include the years that are
    # relevant for the historical-only dataset: these are years
    # that are >= smallest_end_year and <= largest_end_year.
    df_hist = df_hist.loc[
        smallest_end_year:largest_end_year, :]

    # Remove any rows that contain on the value zero
    df_hist = df_hist.loc[
        (df_hist != 0).any(axis=1)]

    # Check whether the dataframe is empty and save if not. This fixes an issue
    # where the CGWL isn't calculated in some years in some scenarios
    # (the latter years of observed-202x) due to no "future" ERFs being
    # available. In this case the CGWL csv would be saved, but empty, which
    # then produced an error later on in the code.
    if not df_hist.empty:
        df_hist.to_csv(
            f'{results_layout.AGGREGATED_FOLDER}/{scen}/' +
            f'ENSEMBLE-MEMBER--{ens}/' +
            f'VARIABLES--{reg_vars}/'
            f'GWI_timeseries-summary-{definition}_HISTORICAL-ONLY_' +
            f'{scen}_' +
            f'ENSEMBLE-MEMBER--{ens}_' +
            f'VARIABLES--{reg_vars}_' +
            f'REGRESSED-YEARS--{min_regressed_range}' +
            f'_to_{max_regressed_range}.csv')
